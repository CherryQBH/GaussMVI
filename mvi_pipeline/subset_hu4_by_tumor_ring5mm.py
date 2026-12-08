#!/usr/bin/env python3
"""
Restrict an HU-bound point cloud to the tumor and its external 5 mm ring.
The output uses ``region_flag`` values 1 for tumor and 2 for ring points.

Purpose:
  - Define the ROI from Segmentation.seg.nrrd for an existing HU-bound cloud.
  - Subset point-level data without reloading CT phases or recomputing HU values.

Inputs:
  --pickle  point_cloud_with_hu4.pickle
  --naf     VP_naf_geometry.pkl for world-to-voxel conversion
  --tumor_seg  Segmentation.seg.nrrd; nonzero voxels are tumor
  --liver_mask optional VP_liver.nrrd restricting the ring to the liver

Output (in the input directory by default):
  point_cloud_with_hu4_tumor_ring5mm.pickle
    - Preserves all keys and subsets arrays whose first dimension is N.
    - Adds region_flag, voxel_idx, and _subset_from_full_idx.
"""

from __future__ import annotations

import argparse
import os
import os.path as osp
import pickle
import sys
from typing import Any

import numpy as np
import nrrd
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bind_hu4_posttrain import _maybe_fix_axis_permutation, world_to_voxel  # noqa: E402
from initialize_rads import build_tumor_ring_5mm_mask  # noqa: E402


def _is_first_dim_n_array(v: Any, n: int) -> bool:
    try:
        a = np.asarray(v)
    except Exception:
        return False
    if a.ndim < 1:
        return False
    return a.shape[0] == n


def main() -> int:
    ap = argparse.ArgumentParser(description="Subset point_cloud_with_hu4 by tumor+ring5mm (write region_flag)")
    ap.add_argument("--pickle", type=str, required=True, help="point_cloud_with_hu4.pickle")
    ap.add_argument("--naf", type=str, required=True, help="VP_naf_geometry.pkl")
    ap.add_argument("--tumor_seg", type=str, required=True, help="Segmentation.seg.nrrd (mask!=0 is tumor)")
    ap.add_argument("--liver_mask", type=str, default=None, help="Optional liver mask to constrain ring")
    ap.add_argument("--out", type=str, default=None, help="Output pickle path")
    ap.add_argument("--radius_mm", type=float, default=5.0, help="Ring radius in mm (default 5.0)")
    args = ap.parse_args()

    if not osp.isfile(args.pickle):
        raise SystemExit(f"pickle not found: {args.pickle}")
    if not osp.isfile(args.naf):
        raise SystemExit(f"naf not found: {args.naf}")
    if not osp.isfile(args.tumor_seg):
        raise SystemExit(f"tumor_seg not found: {args.tumor_seg}")
    if args.liver_mask and (not osp.isfile(args.liver_mask)):
        raise SystemExit(f"liver_mask not found: {args.liver_mask}")

    with open(args.pickle, "rb") as f:
        d = pickle.load(f)
    if "xyz" not in d:
        raise SystemExit(f"{args.pickle} missing key xyz")
    xyz = np.asarray(d["xyz"], dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise SystemExit(f"{args.pickle} xyz shape invalid: {xyz.shape}")
    n = int(xyz.shape[0])
    if n == 0:
        raise SystemExit(f"{args.pickle} has N=0 points")

    # world xyz -> voxel idx using NAF geometry
    voxel_idx, _nVoxel, spacing_mm = world_to_voxel(xyz, args.naf)
    spacing_mm = (float(spacing_mm[0]), float(spacing_mm[1]), float(spacing_mm[2]))

    # masks
    tumor_arr, _ = nrrd.read(args.tumor_seg)
    tumor_mask = (np.asarray(tumor_arr) != 0)
    liver_mask = None
    if args.liver_mask:
        liver_arr, _ = nrrd.read(args.liver_mask)
        liver_mask = (np.asarray(liver_arr) != 0)
        if liver_mask.shape != tumor_mask.shape:
            print(
                f"[subset] warn: liver_mask shape {tuple(liver_mask.shape)} != tumor_seg shape {tuple(tumor_mask.shape)}; "
                "ignore liver_mask",
                file=sys.stderr,
                flush=True,
            )
            liver_mask = None

    # fix axis permutation if needed (NAF->NRRD)
    voxel_idx2, perm = _maybe_fix_axis_permutation(voxel_idx, tumor_mask=tumor_mask, liver_mask=liver_mask)
    voxel_idx = voxel_idx2
    if perm != (0, 1, 2):
        print(f"[subset] axis perm fixed: {perm}", flush=True)

    shp = np.array(tumor_mask.shape, dtype=np.int32)
    idx_clip = np.clip(voxel_idx, a_min=0, a_max=shp[None, :] - 1)
    x, y, z = idx_clip[:, 0], idx_clip[:, 1], idx_clip[:, 2]

    ring_mask = build_tumor_ring_5mm_mask(
        tumor_mask=tumor_mask,
        liver_mask=liver_mask.astype(bool) if liver_mask is not None else None,
        spacing_mm=spacing_mm,
        radius_mm=float(args.radius_mm),
    )

    in_tumor = tumor_mask[x, y, z]
    in_ring = ring_mask[x, y, z]
    keep = (in_tumor | in_ring)
    kept_idx = np.nonzero(keep)[0].astype(np.int32)

    # Extra geometric context: distance to tumor surface in mm.
    # - outside: dist_out_mm = distance to nearest tumor voxel (0 on tumor surface/outside touching)
    # - inside:  dist_in_mm  = distance to nearest non-tumor voxel (0 on tumor boundary)
    dist_out_mm = distance_transform_edt(~tumor_mask, sampling=spacing_mm).astype(np.float32)
    dist_in_mm = distance_transform_edt(tumor_mask, sampling=spacing_mm).astype(np.float32)
    dist_out_pts = dist_out_mm[x, y, z].astype(np.float32)
    dist_in_pts = dist_in_mm[x, y, z].astype(np.float32)
    # dist_to_tumor_mm: 0 for tumor points, (0..radius] for ring points (may be slightly >radius due to clipping)
    dist_to_tumor_mm = np.zeros(int(keep.sum()), dtype=np.float32)
    dist_to_tumor_mm[in_ring[keep]] = dist_out_pts[keep][in_ring[keep]]
    # signed_dist_mm: tumor negative (depth inside), ring positive (distance outside)
    signed_dist_mm = dist_out_pts[keep].astype(np.float32)
    signed_dist_mm[in_tumor[keep]] = -dist_in_pts[keep][in_tumor[keep]]

    out = dict(d)
    out["_subset_from_full_idx"] = kept_idx
    out["voxel_idx"] = voxel_idx[keep].astype(np.int32)
    region_flag = np.zeros(int(keep.sum()), dtype=np.int8)
    region_flag[in_tumor[keep]] = 1
    region_flag[in_ring[keep]] = 2
    out["region_flag"] = region_flag
    out["dist_to_tumor_mm"] = dist_to_tumor_mm
    out["signed_dist_mm"] = signed_dist_mm
    out["_tumor_ring5mm_from_seg"] = True
    out["_tumor_seg"] = osp.abspath(args.tumor_seg)
    out["_naf"] = osp.abspath(args.naf)
    out["_radius_mm"] = float(args.radius_mm)

    # sync-crop all arrays that match first-dim N
    for k, v in list(out.items()):
        if k in ("_subset_from_full_idx", "voxel_idx", "region_flag"):
            continue
        if _is_first_dim_n_array(v, n):
            out[k] = np.asarray(v)[keep]

    if not args.out:
        args.out = osp.join(osp.dirname(osp.abspath(args.pickle)), "point_cloud_with_hu4_tumor_ring5mm.pickle")
    os.makedirs(osp.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(out, f)

    print(
        f"[subset] wrote {args.out} | kept {int(keep.sum())}/{n} "
        f"(tumor={int(in_tumor.sum())}, ring={int(in_ring.sum())})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

