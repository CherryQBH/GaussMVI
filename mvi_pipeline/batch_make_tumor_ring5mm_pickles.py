#!/usr/bin/env python3
"""
Create tumor-plus-5-mm-ring point-cloud subsets for every case in a manifest:
  point_cloud_with_hu4.pickle -> point_cloud_with_hu4_tumor_ring5mm.pickle

The output manifest preserves ``patient_id`` and ``label`` and replaces
``pickle_path`` when subset generation succeeds.

Example:
  python mvi_pipeline/batch_make_tumor_ring5mm_pickles.py \
    --in_manifest /path/to/mvi_manifest_spt.csv \
    --out_manifest /path/to/mvi_manifest_spt_tumor_ring5mm.csv
"""

from __future__ import annotations

import argparse
import csv
import os.path as osp
import subprocess
import sys
import glob
import time


def main() -> int:
    ap = argparse.ArgumentParser(description="Batch make tumor+ring5mm subset pickles from hu4 pickles")
    ap.add_argument("--in_manifest", type=str, required=True)
    ap.add_argument("--out_manifest", type=str, required=True)
    ap.add_argument("--radius_mm", type=float, default=5.0)
    ap.add_argument("--force", action="store_true", help="Overwrite existing tumor_ring5mm pickles")
    args = ap.parse_args()

    rows = []
    with open(args.in_manifest, "r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for rr in r:
            pid = (rr.get("patient_id") or rr.get("id") or "").strip()
            pkl = (rr.get("pickle_path") or rr.get("pickle") or "").strip()
            lab = (rr.get("label") or rr.get("mvi") or "").strip()
            if not pid or not pkl or lab == "":
                continue
            rows.append((pid, pkl, lab))
    if not rows:
        raise SystemExit("No rows in manifest.")

    ok = 0
    fail = 0
    out_rows = []
    script = osp.join(osp.dirname(osp.abspath(__file__)), "subset_hu4_by_tumor_ring5mm.py")

    for pid, pkl, lab in rows:
        t0 = time.time()
        # pkl: .../<name>/result_pipeline_batch/point_cloud/iteration_2000/point_cloud_with_hu4.pickle
        # dirname(pkl) is .../iteration_2000, go up 3 levels -> .../<name>/
        patient_dir = osp.abspath(osp.join(osp.dirname(pkl), "..", "..", ".."))
        naf = osp.join(patient_dir, "VP_naf_geometry.pkl")
        # tumor seg: any *.seg.nrrd under patient_dir
        seg_candidates = sorted(glob.glob(osp.join(patient_dir, "*.seg.nrrd")))
        if not seg_candidates:
            seg = ""
        else:
            # prefer Segmentation*.seg.nrrd if present
            preferred = [s for s in seg_candidates if osp.basename(s).lower().startswith("segmentation")]
            seg = preferred[0] if preferred else seg_candidates[0]
        liver = osp.join(patient_dir, "VP_liver.nrrd")
        out_pkl = osp.join(osp.dirname(pkl), "point_cloud_with_hu4_tumor_ring5mm.pickle")

        target = pkl
        if (not args.force) and osp.isfile(out_pkl):
            target = out_pkl
            ok += 1
            print(f"[ok-exists] {pid} -> {target} ({time.time()-t0:.2f}s)", flush=True)
        else:
            if not osp.isfile(pkl) or not osp.isfile(naf) or (not seg) or (not osp.isfile(seg)):
                fail += 1
                print(
                    f"[skip] {pid} missing: "
                    f"pkl={osp.isfile(pkl)} naf={osp.isfile(naf)} seg={bool(seg and osp.isfile(seg))}",
                    flush=True,
                )
            else:
                cmd = [
                    sys.executable,
                    script,
                    "--pickle",
                    pkl,
                    "--naf",
                    naf,
                    "--tumor_seg",
                    seg,
                    "--radius_mm",
                    str(args.radius_mm),
                ]
                if osp.isfile(liver):
                    cmd += ["--liver_mask", liver]
                try:
                    subprocess.run(cmd, check=True)
                    if osp.isfile(out_pkl):
                        target = out_pkl
                        ok += 1
                        print(f"[ok] {pid} -> {target} ({time.time()-t0:.2f}s)", flush=True)
                    else:
                        fail += 1
                        print(f"[fail] {pid} no output written ({time.time()-t0:.2f}s)", flush=True)
                except subprocess.CalledProcessError:
                    fail += 1
                    print(f"[fail] {pid} subprocess error ({time.time()-t0:.2f}s)", flush=True)

        out_rows.append((pid, target, lab))

    with open(args.out_manifest, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["patient_id", "pickle_path", "label"])
        w.writeheader()
        for pid, target, lab in out_rows:
            w.writerow({"patient_id": pid, "pickle_path": target, "label": lab})

    print(f"[batch_subset] wrote {args.out_manifest} | ok={ok} fail={fail}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

