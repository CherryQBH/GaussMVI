"""Initialize a Gaussian point cloud from CT HU volumes and binary masks."""

import os
import numpy as np
import argparse
import random
import nibabel as nib
import nrrd
from scipy.ndimage import distance_transform_edt
from skimage import measure

# Fix sampling seeds for reproducibility.
random.seed(1234)
np.random.seed(1234)

def load_nrrd_hu(nrrd_path):
    """Load an NRRD CT volume without resampling or reorientation."""
    try:
        hu_vol, _ = nrrd.read(nrrd_path)
        hu_vol = hu_vol.astype(np.float32)
        print(f"Loaded NRRD: shape={hu_vol.shape}, HU range=[{np.min(hu_vol):.1f}, {np.max(hu_vol):.1f}]")
        return hu_vol
    except Exception as e:
        raise ValueError(f"Failed to load NRRD: {e}")

def load_mask(mask_path, match_shape):
    """Load a binary mask and validate its shape against the CT volume."""
    if mask_path.endswith(('.pkl', '.pickle')):
        import pickle
        with open(mask_path, 'rb') as f:
            data = pickle.load(f)
        mask = data['image'] if isinstance(data, dict) else data
    elif mask_path.endswith('.nii.gz'):
        nii_img = nib.load(mask_path)
        mask = nii_img.get_fdata()
    elif mask_path.endswith('.nrrd'):
        mask, _ = nrrd.read(mask_path)
    else:
        raise ValueError(f"Unsupported mask format: {mask_path}")

    mask = mask.astype(bool)
    # Reject mismatches rather than silently reorienting medical data.
    if mask.shape != match_shape:
        raise ValueError(f"Mask shape {mask.shape} does not match CT shape {match_shape}")
    print(f"Loaded mask: shape={mask.shape}, foreground={np.sum(mask)/mask.size:.2%}")
    return mask

def hu2density(hu_val, hu_norm_max=1000, density_min=0.05, density_max=0.5):
    """Map HU values to Gaussian density without projection data."""
    hu_clipped = np.clip(hu_val, a_min=0, a_max=hu_norm_max)
    return density_min + (hu_clipped / hu_norm_max) * (density_max - density_min)

def boundary_sampling(mask, num_points, name="boundary"):
    """Sample surface points from a binary mask."""
    print(f"\nSampling {name} surface...")
    if mask is None or np.sum(mask) == 0:
        print(f"Warning: {name} mask is empty; no points sampled")
        return np.empty((0, 3), dtype=np.float32)

    try:
        verts, _, _, _ = measure.marching_cubes(
            volume=mask.astype(float),
            level=0.5,
            step_size=1,
            allow_degenerate=False
        )
    except Exception as e:
        print(f"{name} marching-cubes sampling failed ({e}); trying a binary edge")
        from scipy.ndimage import binary_dilation, binary_erosion
        edge_mask = binary_dilation(mask) & ~binary_erosion(mask)
        verts = np.argwhere(edge_mask)

    if len(verts) == 0:
        print(f"Warning: no {name} boundary points found")
        return np.empty((0, 3), dtype=np.float32)

    # Match the requested count by sampling with or without replacement.
    if len(verts) > num_points:
        verts = verts[np.random.choice(len(verts), num_points, replace=False)]
    elif len(verts) < num_points:
        print(f"Warning: only {len(verts)} {name} points found; sampling with replacement")
        verts = verts[np.random.choice(len(verts), num_points, replace=True)]

    print(f"Completed {name} sampling: {len(verts)} candidate points")
    return verts.astype(np.float32)

def density_weighted_sampling(hu_vol, mask, dw_hu_min, num_dw_points, name="interior"):
    """Sample mask voxels with weights derived from HU values."""
    print(f"\nSampling {name} with HU weighting (minimum HU={dw_hu_min})...")
    if mask is None or np.sum(mask) == 0:
        print(f"Warning: {name} mask is empty; no points sampled")
        return np.empty((0, 3), dtype=np.float32)

    # Filter to mask voxels meeting the HU threshold.
    valid_mask = (hu_vol >= dw_hu_min) & mask

    valid_indices = np.argwhere(valid_mask)
    if len(valid_indices) == 0:
        print(f"Warning: no {name} voxels meet the HU threshold; using the full mask")
        valid_indices = np.argwhere(mask)
        valid_hu = hu_vol[mask]
    else:
        valid_hu = hu_vol[valid_mask]

    if len(valid_indices) == 0:
        return np.empty((0, 3), dtype=np.float32)

    # Compute HU-derived sampling weights.
    # Shift weights to keep them nonnegative.
    valid_hu_shifted = valid_hu - np.min(valid_hu) + 1e-5
    valid_weights = valid_hu_shifted / valid_hu_shifted.sum()

    # Draw points according to normalized HU weights.
    if len(valid_indices) > num_dw_points:
        sampled_idx = np.random.choice(len(valid_indices), num_dw_points, replace=False, p=valid_weights)
    else:
        print(f"Warning: only {len(valid_indices)} valid voxels; sampling with replacement")
        sampled_idx = np.random.choice(len(valid_indices), num_dw_points, replace=True, p=valid_weights)

    sampled_points = valid_indices[sampled_idx].astype(np.float32)
    print(f"Completed {name} density-weighted sampling: {len(sampled_points)} points")
    return sampled_points

def sample_liver_residual_points(hu_vol, liver_mask, tumor_mask, dw_hu_min, num_points):
    """Sample liver voxels outside the tumor mask."""
    if liver_mask is None or np.sum(liver_mask) == 0 or num_points <= 0:
        return np.empty((0, 3), dtype=np.float32)

    if tumor_mask is not None:
        residual_mask = liver_mask & (~tumor_mask)
    else:
        residual_mask = liver_mask.copy()

    if np.sum(residual_mask) == 0:
        print("Warning: residual liver mask is empty; using the full liver mask")
        residual_mask = liver_mask

    return density_weighted_sampling(
        hu_vol=hu_vol,
        mask=residual_mask,
        dw_hu_min=dw_hu_min,
        num_dw_points=num_points,
        name="residual liver"
    )

def voxel_to_normalized_world(xyz, naf_path):
    """Convert voxel indices to normalized NAF world coordinates."""
    import pickle
    with open(naf_path, "rb") as f:
        data = pickle.load(f)

    dVoxel = np.array(data["dVoxel"], dtype=np.float32) / 1000.0
    nVoxel = np.array(data["nVoxel"], dtype=np.float32)
    sVoxel = nVoxel * dVoxel
    offOrigin = np.array(data["offOrigin"], dtype=np.float32) / 1000.0

    scene_scale = 2.0 / np.max(sVoxel)
    dVoxel_scaled = dVoxel * scene_scale
    offOrigin_scaled = offOrigin * scene_scale

    xyz_scaled = offOrigin_scaled[None, :] + dVoxel_scaled[None, :] * (
        xyz - nVoxel[None, :] / 2.0 + 0.5
    )
    return xyz_scaled.astype(np.float32), float(scene_scale)

def load_phase_hu(path):
    """Load one phase HU volume from NRRD or NIfTI."""
    if path is None:
        return None
    if path.endswith(".nrrd"):
        vol, _ = nrrd.read(path)
        return vol.astype(np.float32)
    if path.endswith(".nii.gz"):
        return nib.load(path).get_fdata().astype(np.float32)
    raise ValueError(f"Unsupported phase volume format: {path}")

def build_tumor_ring_5mm_mask(
    tumor_mask,
    liver_mask=None,
    spacing_mm=(1.0, 1.0, 1.0),
    radius_mm=5.0,
):
    """Build an optional liver-constrained ring outside the tumor mask."""
    if tumor_mask is None:
        raise ValueError("tumor_mask is required")
    if not np.any(tumor_mask):
        return np.zeros_like(tumor_mask, dtype=bool)
    distance_mm = distance_transform_edt(~tumor_mask, sampling=spacing_mm)
    ring = (distance_mm <= radius_mm) & (~tumor_mask)
    if liver_mask is not None:
        ring &= liver_mask
    return ring


def gather_hu_at_voxels(vol: np.ndarray, voxel_xyz: np.ndarray) -> np.ndarray:
    """Gather HU values at clipped (N, 3) voxel indices."""
    idx = np.clip(
        voxel_xyz.astype(np.int32),
        a_min=0,
        a_max=np.array(vol.shape, dtype=np.int32)[None, :] - 1,
    )
    x, y, z = idx[:, 0], idx[:, 1], idx[:, 2]
    return vol[x, y, z].astype(np.float32)


def init_rads_point_cloud(args):
    """Initialize a RADS point cloud without projection data."""
    # Load CT and masks.
    hu_vol = load_nrrd_hu(args.nrrd_path)

    liver_mask = load_mask(args.liver_mask, hu_vol.shape) if args.liver_mask else None
    tumor_mask = load_mask(args.tumor_mask, hu_vol.shape) if args.tumor_mask else None

    # Allocate the sampling budget across anatomical regions.
    num_liver_residual = int(args.n_points * args.ratio_liver_edge)
    num_tumor_edge = int(args.n_points * args.ratio_tumor_edge)
    num_tumor_inside = args.n_points - num_liver_residual - num_tumor_edge

    # Sample each anatomical region.
    points_list = []

    # Residual liver points.
    if liver_mask is not None and num_liver_residual > 0:
        liver_residual_pts = sample_liver_residual_points(
            hu_vol=hu_vol,
            liver_mask=liver_mask,
            tumor_mask=tumor_mask,
            dw_hu_min=args.dw_hu_min,
            num_points=num_liver_residual
        )
        if len(liver_residual_pts) > 0:
            points_list.append(liver_residual_pts)

    # Tumor boundary points.
    if tumor_mask is not None and num_tumor_edge > 0:
        tumor_edge_pts = boundary_sampling(tumor_mask, num_tumor_edge, name="tumor boundary")
        if len(tumor_edge_pts) > 0:
            points_list.append(tumor_edge_pts)

    # Tumor interior points.
    if tumor_mask is not None and num_tumor_inside > 0:
        tumor_inside_pts = density_weighted_sampling(
            hu_vol=hu_vol,
            mask=tumor_mask,
            dw_hu_min=args.dw_hu_min,
            num_dw_points=num_tumor_inside,
            name="tumor interior"
        )
        if len(tumor_inside_pts) > 0:
            points_list.append(tumor_inside_pts)

    # At least one anatomical region must contribute points.
    if not points_list:
        raise ValueError("No points were sampled; check masks and sampling parameters.")

    # Merge regions and enforce the requested total count.
    all_points = np.vstack(points_list)
    if len(all_points) > args.n_points:
        all_points = all_points[np.random.choice(len(all_points), args.n_points, replace=False)]
    elif len(all_points) < args.n_points:
        print(f"Warning: {len(all_points)} points available; sampling with replacement to reach {args.n_points}")
        all_points = all_points[np.random.choice(len(all_points), args.n_points, replace=True)]

    # Compute density from HU values.
    # Gather HU values at sampled voxel locations.
    point_hu = []
    for (x, y, z) in all_points.astype(int):
        point_hu.append(hu_vol[x, y, z])
    point_hu = np.array(point_hu)
    point_density = hu2density(
        point_hu,
        hu_norm_max=args.hu_norm_max,
        density_min=0.05,
        density_max=args.random_density_max
    )

    # Optionally bind all four HU phases at sampled voxels.
    extras = []
    if getattr(args, "bind_hu4", False):
        if not (args.ap_path and args.un_path and args.vp_path):
            raise ValueError("--bind_hu4 requires --ap_path, --un_path, and --vp_path")

        ap_vol = load_phase_hu(args.ap_path)
        un_vol = load_phase_hu(args.un_path)
        vp_vol = load_phase_hu(args.vp_path)
        dp_vol = load_phase_hu(args.dp_path) if args.dp_path else None

        if ap_vol.shape != hu_vol.shape or un_vol.shape != hu_vol.shape or vp_vol.shape != hu_vol.shape:
            raise ValueError("AP/UN/VP shapes must match --nrrd_path")
        if dp_vol is not None and dp_vol.shape != hu_vol.shape:
            raise ValueError("DP shape must match --nrrd_path")

        hu_ap = gather_hu_at_voxels(ap_vol, all_points)
        hu_un = gather_hu_at_voxels(un_vol, all_points)
        hu_vp = gather_hu_at_voxels(vp_vol, all_points)
        if dp_vol is None:
            hu_dp = np.zeros_like(hu_ap, dtype=np.float32)
        else:
            hu_dp = gather_hu_at_voxels(dp_vol, all_points)

        extras = [hu_ap[:, None], hu_un[:, None], hu_vp[:, None], hu_dp[:, None]]
        print(
            "Bound four HU phases: "
            f"AP[{hu_ap.min():.1f},{hu_ap.max():.1f}] "
            f"UN[{hu_un.min():.1f},{hu_un.max():.1f}] "
            f"VP[{hu_vp.min():.1f},{hu_vp.max():.1f}] "
            f"DP[{hu_dp.min():.1f},{hu_dp.max():.1f}]"
        )


    # Save voxel coordinates, density, and optional HU arrays.
    final_cloud = np.concatenate([all_points.astype(np.float32), point_density[:, None]] + extras, axis=1)
    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    np.save(args.output, final_cloud)

    # Optionally save normalized world coordinates.
    if getattr(args, "naf_path", None):
        normalized_xyz, scene_scale = voxel_to_normalized_world(all_points, args.naf_path)
        normalized_cloud = np.concatenate([normalized_xyz, point_density[:, None]] + extras, axis=1)
        normalized_output = args.output_normalized
        if not normalized_output:
            base, ext = os.path.splitext(args.output)
            normalized_output = f"{base}_normalized{ext if ext else '.npy'}"
        np.save(normalized_output, normalized_cloud)
        print(f"Wrote normalized point cloud: {normalized_output} (scene_scale={scene_scale:.4f})")
        print(f"Normalized coordinate range: X[{np.min(normalized_xyz[:,0]):.4f}, {np.max(normalized_xyz[:,0]):.4f}] | "
              f"Y[{np.min(normalized_xyz[:,1]):.4f}, {np.max(normalized_xyz[:,1]):.4f}] | "
              f"Z[{np.min(normalized_xyz[:,2]):.4f}, {np.max(normalized_xyz[:,2]):.4f}]")

    # Report voxel-coordinate output statistics.
    print("\n========== initialization complete ==========")
    print(f"Voxel-coordinate output: {args.output}")
    print(f"Point count: {len(final_cloud)}")
    print(f"Coordinate range: X[{np.min(all_points[:,0]):.1f}, {np.max(all_points[:,0]):.1f}] | "
          f"Y[{np.min(all_points[:,1]):.1f}, {np.max(all_points[:,1]):.1f}] | "
          f"Z[{np.min(all_points[:,2]):.1f}, {np.max(all_points[:,2]):.1f}]")
    print(f"Density range: [{np.min(point_density):.4f}, {np.max(point_density):.4f}]")
    print(f"HU range: [{np.min(point_hu):.1f}, {np.max(point_hu):.1f}]")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Initialize a RADS point cloud from CT and masks")

    # Core inputs and output.
    parser.add_argument('--nrrd_path', type=str, required=True, help="CT HU volume in NRRD format")
    parser.add_argument('--liver_mask', type=str, required=True, help="Binary liver mask")
    parser.add_argument('--tumor_mask', type=str, required=True, help="Binary tumor mask")
    parser.add_argument('--output', type=str, required=True, help="Output NPY with XYZ and density")

    # Sampling parameters.
    parser.add_argument('--n_points', type=int, default=5000, help="Total point count")
    parser.add_argument('--ratio_liver_edge', type=float, default=0.4, help="Residual liver fraction")
    parser.add_argument('--ratio_tumor_edge', type=float, default=0.2, help="Tumor boundary fraction")

    # HU mapping and optional normalized output.
    parser.add_argument('--dw_hu_min', type=float, default=-100, help="Minimum HU for interior sampling")
    parser.add_argument('--hu_norm_max', type=float, default=1000, help="HU normalization upper bound")
    parser.add_argument('--random_density_max', type=float, default=0.5, help="Density mapping upper bound")
    parser.add_argument('--naf_path', type=str, default=None, help="NAF geometry for normalized coordinates")
    parser.add_argument('--output_normalized', type=str, default=None, help="Optional normalized point-cloud path")
    parser.add_argument(
        '--bind_hu4',
        action='store_true',
        help="Append AP/UN/VP/DP HU values at sampled voxels",
    )
    parser.add_argument('--ap_path', type=str, default=None, help="AP HU volume")
    parser.add_argument('--un_path', type=str, default=None, help="UN HU volume")
    parser.add_argument('--vp_path', type=str, default=None, help="VP HU volume")
    parser.add_argument('--dp_path', type=str, default=None, help="Optional DP HU volume")

    args = parser.parse_args()
    init_rads_point_cloud(args)
