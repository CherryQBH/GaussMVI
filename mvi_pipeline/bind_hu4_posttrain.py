"""
Bind AP/UN/VP/DP HU values to final trained Gaussian coordinates and write
the enriched point cloud to a new pickle.

Optionally retain only points inside the tumor or its external 5 mm ring.

Binding is performed after training because Gaussian coordinates move during
optimization and only final coordinates match the final reconstruction.

Output keys:
  - hu_ap, hu_un, hu_vp, hu_dp: (N,) float32
  - voxel_idx: (N, 3) int32 when requested
  - _hu4_bound_posttrain         True
  - _source_pickle: absolute source pickle path

Example:
  python bind_hu4_posttrain.py \\
    --pickle_path result_multi_nrrd_debug/point_cloud/iteration_5000/point_cloud.pickle \\
    --naf_path /path/to/VP_proj.pkl \\
    --ref_nrrd /path/to/VP.nrrd \\
    --tumor_mask /path/to/Segmentation.seg.nrrd \\
    --ap_path ... --un_path ... --vp_path ... [--dp_path ...]
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from initialize_rads import build_tumor_ring_5mm_mask, load_mask, load_nrrd_hu, load_phase_hu  # noqa: E402


def world_to_voxel(xyz: np.ndarray, naf_path: str) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Map NAF world coordinates to nearest integer voxel indices."""
    with open(naf_path, "rb") as f:
        data = pickle.load(f)
    dVoxel = np.array(data["dVoxel"], dtype=np.float64) / 1000.0
    nVoxel = np.array(data["nVoxel"], dtype=np.float64)
    sVoxel = nVoxel * dVoxel
    offOrigin = np.array(data["offOrigin"], dtype=np.float64) / 1000.0

    scene_scale = 2.0 / np.max(sVoxel)
    dVoxel_scaled = dVoxel * scene_scale
    offOrigin_scaled = offOrigin * scene_scale

    voxel = (xyz - offOrigin_scaled[None, :]) / dVoxel_scaled[None, :] + nVoxel[None, :] / 2.0 - 0.5
    return np.rint(voxel).astype(np.int32), nVoxel.astype(int), tuple(np.array(data["dVoxel"], dtype=np.float32))

def voxel_to_physical_mm(voxel_idx: np.ndarray, naf_path: str) -> np.ndarray:
    """
    Convert voxel indices to physical millimeter coordinates.

    Returned coordinates use scanner geometry and exclude scene scaling.
    """
    with open(naf_path, "rb") as f:
        data = pickle.load(f)
    dVoxel_mm = np.array(data["dVoxel"], dtype=np.float32)  # (3,) mm
    nVoxel = np.array(data["nVoxel"], dtype=np.float32)     # (3,)
    offOrigin_mm = np.array(data["offOrigin"], dtype=np.float32)  # (3,) mm
    v = voxel_idx.astype(np.float32)
    phys = offOrigin_mm[None, :] + dVoxel_mm[None, :] * (v - nVoxel[None, :] / 2.0 + 0.5)
    return phys.astype(np.float32)


def _gather_hu(vol: np.ndarray, voxel_idx: np.ndarray) -> np.ndarray:
    # Clip indices to valid bounds.
    shp = np.array(vol.shape, dtype=np.int32)
    idx = np.clip(voxel_idx, a_min=0, a_max=shp[None, :] - 1)
    x, y, z = idx[:, 0], idx[:, 1], idx[:, 2]
    return vol[x, y, z].astype(np.float32)

def _mask_hits(mask: np.ndarray, voxel_idx: np.ndarray) -> int:
    """Count how many points fall into mask==True (with clipping)."""
    shp = np.array(mask.shape, dtype=np.int32)
    idx = np.clip(voxel_idx, a_min=0, a_max=shp[None, :] - 1)
    x, y, z = idx[:, 0], idx[:, 1], idx[:, 2]
    return int(np.sum(mask[x, y, z]))


def _maybe_fix_axis_permutation(
    voxel_idx: np.ndarray,
    *,
    tumor_mask: np.ndarray | None,
    liver_mask: np.ndarray | None,
) -> tuple[np.ndarray, tuple[int, int, int]]:
    """
    Choose the axis permutation maximizing overlap with supplied masks.
    """
    perms = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    best_perm = (0, 1, 2)
    best_score = (-1, -1)  # (tumor_hits, liver_hits)

    for perm in perms:
        idxp = voxel_idx[:, perm]
        th = _mask_hits(tumor_mask, idxp) if tumor_mask is not None else -1
        lh = _mask_hits(liver_mask, idxp) if liver_mask is not None else -1
        score = (th, lh)
        if score > best_score:
            best_score = score
            best_perm = perm

    return voxel_idx[:, best_perm], best_perm


def main() -> None:
    p = argparse.ArgumentParser(description="Bind four-phase HU values after training")
    p.add_argument("--pickle_path", type=str, required=True, help="Input point_cloud.pickle")
    p.add_argument("--naf_path", type=str, required=True, help="NAF geometry used for training")
    p.add_argument("--ref_nrrd", type=str, required=True, help="Reference HU NRRD for shape validation")
    p.add_argument(
        "--tumor_mask",
        type=str,
        default=None,
        help="Optional tumor mask restricting points to tumor plus external ring",
    )
    p.add_argument(
        "--liver_mask",
        type=str,
        default=None,
        help="Optional liver mask restricting the ring to liver voxels",
    )
    p.add_argument("--ap_path", type=str, required=True)
    p.add_argument("--un_path", type=str, required=True)
    p.add_argument("--vp_path", type=str, required=True)
    p.add_argument("--dp_path", type=str, default=None)
    p.add_argument(
        "--out_pickle",
        type=str,
        default=None,
        help="Output pickle; defaults to point_cloud_with_hu4.pickle",
    )
    p.add_argument("--save_voxel_idx", action="store_true", help="Save voxel_idx in the output")
    p.add_argument("--radius_mm", type=float, default=5.0, help="External ring radius in millimeters")
    p.add_argument("--save_physical_mm", action="store_true", help="Save physical_xyz_mm for retained points")
    p.add_argument(
        "--out_points_npz",
        type=str,
        default=None,
        help="Optional NPZ containing physical_xyz_mm and HU arrays",
    )
    args = p.parse_args()

    ref = load_nrrd_hu(args.ref_nrrd)
    shape = ref.shape
    tumor_mask = load_mask(args.tumor_mask, shape) if args.tumor_mask else None
    liver_mask = load_mask(args.liver_mask, shape) if args.liver_mask else None

    ap_vol = load_phase_hu(args.ap_path)
    un_vol = load_phase_hu(args.un_path)
    vp_vol = load_phase_hu(args.vp_path)
    dp_vol = load_phase_hu(args.dp_path) if args.dp_path else None

    for name, vol in [("AP", ap_vol), ("UN", un_vol), ("VP", vp_vol)]:
        if vol.shape != shape:
            raise ValueError(f"{name} shape {vol.shape} does not match reference shape {shape}")
    if dp_vol is not None and dp_vol.shape != shape:
        raise ValueError(f"DP shape {dp_vol.shape} does not match reference shape {shape}")

    with open(args.pickle_path, "rb") as f:
        data = pickle.load(f)
    if "xyz" not in data:
        raise KeyError("Input pickle must contain 'xyz'")
    xyz = np.asarray(data["xyz"], dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"xyz must have shape (N, 3), got {xyz.shape}")

    voxel_idx, _nVoxel, spacing_mm = world_to_voxel(xyz, args.naf_path)
    spacing_mm = (float(spacing_mm[0]), float(spacing_mm[1]), float(spacing_mm[2]))

    # Resolve axis order only when masks are available.
    chosen_perm = (0, 1, 2)
    if tumor_mask is not None or liver_mask is not None:
        voxel_idx2, chosen_perm = _maybe_fix_axis_permutation(
            voxel_idx, tumor_mask=tumor_mask, liver_mask=liver_mask
        )
        if chosen_perm != (0, 1, 2):
            print(f"Detected an axis-order mismatch; using NAF-to-NRRD permutation {chosen_perm}")
        voxel_idx = voxel_idx2

    keep = None
    region_flag = None
    if tumor_mask is not None:
        idx_clip = np.clip(voxel_idx, a_min=0, a_max=np.array(shape, dtype=np.int32)[None, :] - 1)
        x, y, z = idx_clip[:, 0], idx_clip[:, 1], idx_clip[:, 2]
        ring_mask = build_tumor_ring_5mm_mask(
            tumor_mask=tumor_mask,
            liver_mask=liver_mask,
            spacing_mm=spacing_mm,
            radius_mm=float(args.radius_mm),
        )
        in_tumor = tumor_mask[x, y, z].astype(bool)
        in_ring = ring_mask[x, y, z].astype(bool)
        keep = (in_tumor | in_ring)
        region_flag = np.zeros(len(voxel_idx), dtype=np.int8)
        region_flag[in_tumor] = 1
        region_flag[in_ring] = 2
        kept_n = int(np.sum(keep))
        print(
            f"Tumor plus external {float(args.radius_mm):g} mm points: {kept_n}/{len(voxel_idx)} "
            f"(tumor={int(np.sum(in_tumor))}, ring={int(np.sum(in_ring))})"
        )
        if kept_n == 0:
            # Preserve an empty subset so batch processing can continue.
            print("Warning: no tumor or ring points matched; writing an empty subset", file=sys.stderr)

    dist_to_tumor_mm = None
    signed_dist_mm = None
    if keep is not None:
        kept_idx = np.nonzero(keep)[0].astype(np.int32)
        voxel_idx_kept = voxel_idx[keep]
        region_flag_kept = region_flag[keep].astype(np.int8) if region_flag is not None else None
        hu_ap = _gather_hu(ap_vol, voxel_idx_kept)
        hu_un = _gather_hu(un_vol, voxel_idx_kept)
        hu_vp = _gather_hu(vp_vol, voxel_idx_kept)
        if dp_vol is None:
            hu_dp = np.zeros_like(hu_ap, dtype=np.float32)
        else:
            hu_dp = _gather_hu(dp_vol, voxel_idx_kept)

        dist_out_mm = distance_transform_edt(~tumor_mask, sampling=spacing_mm).astype(np.float32)
        dist_in_mm = distance_transform_edt(tumor_mask, sampling=spacing_mm).astype(np.float32)
        dist_out_pts = dist_out_mm[x, y, z].astype(np.float32)
        dist_in_pts = dist_in_mm[x, y, z].astype(np.float32)
        dist_to_tumor_mm = np.zeros(int(keep.sum()), dtype=np.float32)
        dist_to_tumor_mm[in_ring[keep]] = dist_out_pts[keep][in_ring[keep]]
        signed_dist_mm = dist_out_pts[keep].astype(np.float32)
        signed_dist_mm[in_tumor[keep]] = -dist_in_pts[keep][in_tumor[keep]]
    else:
        kept_idx = None
        voxel_idx_kept = voxel_idx
        region_flag_kept = None
        hu_ap = _gather_hu(ap_vol, voxel_idx_kept)
        hu_un = _gather_hu(un_vol, voxel_idx_kept)
        hu_vp = _gather_hu(vp_vol, voxel_idx_kept)
        if dp_vol is None:
            hu_dp = np.zeros_like(hu_ap, dtype=np.float32)
        else:
            hu_dp = _gather_hu(dp_vol, voxel_idx_kept)

    out = dict(data)
    if kept_idx is not None:
        out["_subset_from_full_idx"] = kept_idx
        # Subset every point-level array while preserving model-level fields.
        for k, v in list(out.items()):
            try:
                arr = np.asarray(v)
            except Exception:
                continue
            if arr.ndim >= 1 and arr.shape[0] == len(keep):
                out[k] = arr[keep]
    out["hu_ap"] = hu_ap
    out["hu_un"] = hu_un
    out["hu_vp"] = hu_vp
    out["hu_dp"] = hu_dp
    if region_flag_kept is not None:
        out["region_flag"] = region_flag_kept.astype(np.int8)
    if dist_to_tumor_mm is not None:
        out["dist_to_tumor_mm"] = dist_to_tumor_mm
    if signed_dist_mm is not None:
        out["signed_dist_mm"] = signed_dist_mm
    if args.save_voxel_idx:
        out["voxel_idx"] = voxel_idx_kept.astype(np.int32)
    if args.save_physical_mm:
        out["physical_xyz_mm"] = voxel_to_physical_mm(voxel_idx_kept.astype(np.int32), args.naf_path)
    out["_hu4_bound_posttrain"] = True
    out["_source_pickle"] = os.path.abspath(args.pickle_path)
    out["_radius_mm"] = float(args.radius_mm)

    out_pickle = args.out_pickle
    if not out_pickle:
        d = os.path.dirname(os.path.abspath(args.pickle_path))
        out_pickle = os.path.join(
            d,
            "point_cloud_with_hu4_tumor_ring5mm.pickle"
            if tumor_mask is not None
            else "point_cloud_with_hu4.pickle",
        )
    os.makedirs(os.path.dirname(out_pickle) or ".", exist_ok=True)
    with open(out_pickle, "wb") as f:
        pickle.dump(out, f)
    print(f"Wrote {out_pickle}: N={len(out['hu_ap'])}, with hu_ap/hu_un/hu_vp/hu_dp")

    if args.out_points_npz:
        if not args.save_physical_mm:
            phys = voxel_to_physical_mm(voxel_idx_kept.astype(np.int32), args.naf_path)
        else:
            phys = out["physical_xyz_mm"]
        np.savez(
            args.out_points_npz,
            physical_xyz_mm=phys.astype(np.float32),
            hu_ap=hu_ap.astype(np.float32),
            hu_un=hu_un.astype(np.float32),
            hu_vp=hu_vp.astype(np.float32),
            hu_dp=hu_dp.astype(np.float32),
            region_flag=(region_flag_kept.astype(np.int8) if region_flag_kept is not None else None),
            subset_from_full_idx=(kept_idx.astype(np.int32) if kept_idx is not None else None),
        )
        print(f"Wrote {args.out_points_npz}")


if __name__ == "__main__":
    main()

