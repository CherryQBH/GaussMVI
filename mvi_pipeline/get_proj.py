"""Generate cone-beam CT projections using geometry from a reference pickle."""

import os
import os.path as osp
import tigre
from tigre.utilities.geometry import Geometry
import numpy as np
import pickle
import nibabel as nib
import argparse

# Use the first visible GPU unless the caller overrides the environment.
os.environ["CUDA_VISIBLE_DEVICES"] = "0"


class ConeGeometry_special(Geometry):
    def __init__(self, data):
        Geometry.__init__(self)
        self.DSD = data["DSD"] / 1000
        self.DSO = data["DSO"] / 1000
        self.nDetector = np.array(data["nDetector"])
        self.dDetector = np.array(data["dDetector"]) / 1000
        self.sDetector = self.nDetector * self.dDetector
        self.nVoxel = np.array(data["nVoxel"][::-1])      # TIGRE expects [Z, Y, X] internally
        self.dVoxel = np.array(data["dVoxel"][::-1]) / 1000
        self.sVoxel = self.nVoxel * self.dVoxel
        self.offOrigin = np.array(data["offOrigin"][::-1]) / 1000
        self.offDetector = np.array([data["offDetector"][1], data["offDetector"][0], 0]) / 1000
        self.accuracy = data.get("accuracy", 0.5)
        self.mode = data.get("mode", "cone")
        self.filter = data.get("filter", None)


def convert_to_attenuation(data: np.ndarray, rescale_slope: float, rescale_intercept: float):
    """
    Convert CT data to linear attenuation coefficient (mu) calibrated for liver tissue.
    Assumes CT at ~120 kVp.
    - Water (HU=0)      -> mu = 0.206 cm^-1
    - Liver (HU=55)     -> mu approximately 0.230 cm^-1
    """
    HU = data * rescale_slope + rescale_intercept
    mu_water = 0.206
    k_liver = (0.230 - mu_water) / 55.0  # Approximately 0.000436.
    mu = mu_water + k_liver * HU
    return mu.astype(np.float32)


def load_nifti_image_no_resize(
    nii_path,
    convert,
    slope,
    intercept,
    normalize=True,
    mask_path=None,
):
    """Load a NIfTI volume and optionally apply a same-shaped mask."""
    print(f"Loading NIfTI image from: {nii_path}")
    img_nii = nib.load(nii_path)
    image_ori = img_nii.get_fdata().astype(np.float32)

    # Apply the mask before attenuation conversion.


    if convert:
        print("Converting from HU to attenuation...")
        image = convert_to_attenuation(image_ori, slope, intercept)
    else:
        image = image_ori

    if normalize:
        img_min, img_max = image.min(), image.max()
        if not (np.isclose(img_min, 0) and np.isclose(img_max, 1)):
            print(f"Normalizing from [{img_min:.3f}, {img_max:.3f}] to [0, 1]")
            image = (image - img_min) / (img_max - img_min + 1e-8)

    if mask_path is not None:
        print(f"Applying mask from: {mask_path}")
        mask_nii = nib.load(mask_path)
        mask_data = mask_nii.get_fdata().astype(np.float32)

        # Reject misaligned masks instead of resizing medical data.
        if mask_data.shape != image_ori.shape:
            raise ValueError(
                f"Mask shape {mask_data.shape} does not match image shape {image_ori.shape}"
            )
        image = image * mask_data  # element-wise multiplication
        print("Mask applied.")

    return image, img_nii.shape, img_nii.header.get_zooms()

def generate_projections(ct_path, mask_path, ref_pickle_path, output_path, show=False):
    # Step 1: Load reference config
    with open(ref_pickle_path, "rb") as f:
        ref_data = pickle.load(f)

    for key in ["image", "train", "val"]:
        ref_data.pop(key, None)

    # Step 2: Load NIfTI + MASK
    img, actual_shape, actual_voxel_size_mm = load_nifti_image_no_resize(
        ct_path,
        convert=ref_data.get("convert", False),
        slope=ref_data.get("rescale_slope", 1.0),
        intercept=ref_data.get("rescale_intercept", 0.0),
        normalize=ref_data.get("normalize", True),
        mask_path=mask_path,
    )
    print(f"Actual CT shape: {actual_shape} (X, Y, Z)")
    print(f"Actual voxel size: {actual_voxel_size_mm} mm")

    # Generate projections with the reference acquisition geometry.
    ref_data["nVoxel"] = list(actual_shape)
    ref_data["dVoxel"] = list(actual_voxel_size_mm)
    geo = ConeGeometry_special(ref_data)

    total_angle = ref_data.get("totalAngle", 180)
    start_angle = ref_data.get("startAngle", 0)
    num_train = ref_data["numTrain"]
    if ref_data.get("randomAngle", False):
        train_angles = np.sort(np.random.rand(num_train) * np.deg2rad(total_angle)) + np.deg2rad(start_angle)
    else:
        train_angles = np.linspace(0, np.deg2rad(total_angle), num_train + 1)[:-1] + np.deg2rad(start_angle)
    ref_data["train"] = {"angles": train_angles}

    vol_for_tigre = np.transpose(img, (2, 1, 0)).copy()
    proj_train = tigre.Ax(vol_for_tigre, geo, train_angles)[:, ::-1, :]

    if ref_data.get("noise", 0) > 0 and ref_data.get("normalize", True):
        from tigre.utilities import CTnoise
        print("Adding noise to training projections...")
        proj_train = CTnoise.add(proj_train, Poisson=1e5, Gaussian=np.array([0, ref_data["noise"]]))
        proj_train = np.clip(proj_train, 0, None)
    ref_data["train"]["projections"] = proj_train
    print(proj_train.max())
    ref_data["image"] = img.copy()

    # Validation
    num_val = ref_data.get("numVal", 10)
    val_angles = np.sort(np.random.rand(num_val) * np.pi) + np.deg2rad(start_angle)
    ref_data["val"] = {"angles": val_angles}
    proj_val = tigre.Ax(vol_for_tigre, geo, val_angles)[:, ::-1, :]
    if ref_data.get("noise", 0) > 0 and ref_data.get("normalize", True):
        proj_val = CTnoise.add(proj_val, Poisson=1e5, Gaussian=np.array([0, ref_data["noise"]]))
        proj_val = np.clip(proj_val, 0, None)
    ref_data["val"]["projections"] = proj_val

    if show:
        print("Showing CT slice...")
        tigre.plotimg(img.transpose((2, 0, 1)), dim='z')
        print("Showing training projections...")
        tigre.plotproj(ref_data["train"]["projections"])
        print("Showing validation projections...")
        tigre.plotproj(ref_data["val"]["projections"])

    os.makedirs(osp.dirname(output_path), exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(ref_data, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate projections using REAL nVoxel/dVoxel from NIfTI.")
    parser.add_argument("--ct", required=True)
    parser.add_argument("--mask", required=True)
    parser.add_argument("--ref", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    generate_projections(
        ct_path=args.ct,
        mask_path=args.mask,
        ref_pickle_path=args.ref,
        output_path=args.out,
        show=args.show
    )


if __name__ == "__main__":
    main()
