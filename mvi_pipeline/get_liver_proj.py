"""Generate masked liver CT projections with TIGRE from NRRD or NIfTI volumes."""
from __future__ import annotations


import numpy as np
import nibabel as nib
import nrrd

import argparse

import get_proj as gp

_orig_load = gp.load_nifti_image_no_resize


def _spacing_nrrd(hdr: dict) -> tuple[float, float, float]:
    if "space directions" in hdr:
        dirs = hdr["space directions"]
        sp = []
        for row in dirs:
            a = np.asarray(row, dtype=np.float64)
            sp.append(float(np.linalg.norm(a)))
        if len(sp) == 3:
            return (sp[0], sp[1], sp[2])
    if "spacings" in hdr:
        s = hdr["spacings"]
        if len(s) == 3:
            return (float(s[0]), float(s[1]), float(s[2]))
    return (1.0, 1.0, 1.0)


def load_nifti_image_no_resize(
    nii_path,
    convert,
    slope,
    intercept,
    normalize=True,
    mask_path=None,
):
    pl = str(nii_path).lower()
    if not pl.endswith(".nrrd"):
        return _orig_load(nii_path, convert, slope, intercept, normalize, mask_path)

    print(f"Loading image from: {nii_path}")
    image_ori, hdr = nrrd.read(nii_path)
    image_ori = image_ori.astype(np.float32)
    zooms = _spacing_nrrd(hdr)
    actual_shape = image_ori.shape

    if convert:
        print("Converting from HU to attenuation...")
        image = gp.convert_to_attenuation(image_ori, slope, intercept)
    else:
        image = image_ori

    if normalize:
        img_min, img_max = image.min(), image.max()
        if not (np.isclose(img_min, 0) and np.isclose(img_max, 1)):
            print(f"Normalizing from [{img_min:.3f}, {img_max:.3f}] to [0, 1]")
            image = (image - img_min) / (img_max - img_min + 1e-8)

    if mask_path is not None:
        mpl = str(mask_path).lower()
        print(f"Applying mask from: {mask_path}")
        if mpl.endswith(".nrrd"):
            mask_data, _ = nrrd.read(mask_path)
        else:
            mask_nii = nib.load(mask_path)
            mask_data = mask_nii.get_fdata()
        mask_data = mask_data.astype(np.float32)
        if mask_data.shape != image_ori.shape:
            raise ValueError(
                f"Mask shape {mask_data.shape} does not match image shape {image_ori.shape}"
            )
        image = image * mask_data
        print("Mask applied.")

    return image, actual_shape, zooms


gp.load_nifti_image_no_resize = load_nifti_image_no_resize

from get_proj import generate_projections  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Generate projections (NIfTI/NRRD CT + mask).")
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
        show=args.show,
    )


if __name__ == "__main__":
    main()
