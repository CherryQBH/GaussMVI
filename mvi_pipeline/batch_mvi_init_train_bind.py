#!/usr/bin/env python3
"""
Run initialization, training, and post-training HU binding for multiple cases.

Each ``<root>/<case_id>/`` directory must contain:
  - AP.nrrd UN.nrrd VP.nrrd DP.nrrd
  - VP_liver.nrrd
  - Segmentation*.seg.nrrd (the first lexical match is used)
  - liver_four_proj/AP_proj.pkl, DP_proj.pkl, UN_proj.pkl, VP_proj.pkl
    or enough data to generate them with --gen_proj and --ref_proj_pkl

Outputs include initialization arrays, the model directory, and an HU-bound
point-cloud pickle under the selected training iteration.

With --gen_proj, successful binding keeps compact geometry in
VP_naf_geometry.pkl and removes the large projection directory by default.

Run this script from the repository root so train.py can resolve X2-Gaussian.
"""
from __future__ import annotations

import argparse
import glob
import os
import os.path as osp
import subprocess
import sys

from mvi_proj_pipeline import (
    cleanup_liver_four_proj_keep_naf,
    generate_liver_four_proj,
    naf_path_for_patient,
)


def _first_seg(patient_dir: str) -> str | None:
    masks = sorted(glob.glob(osp.join(patient_dir, "Segmentation*.seg.nrrd")))
    return masks[0] if masks else None


def _proj_four(patient_dir: str) -> tuple[str, str, str, str] | None:
    lf = osp.join(patient_dir, "liver_four_proj")
    names = ("AP_proj.pkl", "DP_proj.pkl", "UN_proj.pkl", "VP_proj.pkl")
    paths = [osp.join(lf, n) for n in names]
    if all(osp.isfile(p) for p in paths):
        return tuple(paths)
    return None


def patient_core_ok(p: str) -> tuple[bool, list[str]]:
    """Check the four NRRD phases, liver mask, and tumor segmentation."""
    miss: list[str] = []
    if not osp.isdir(p):
        return False, [f"directory not found: {p}"]
    for fn in ("AP.nrrd", "UN.nrrd", "VP.nrrd", "DP.nrrd", "VP_liver.nrrd"):
        if not osp.isfile(osp.join(p, fn)):
            miss.append(fn)
    if _first_seg(p) is None:
        miss.append("Segmentation*.seg.nrrd")
    return (len(miss) == 0), miss


def patient_readiness(root: str, name: str) -> tuple[bool, list[str]]:
    """Return full-pipeline readiness and a list of missing inputs."""
    p = osp.join(root, name)
    ok, miss = patient_core_ok(p)
    if not ok:
        return ok, miss
    if _proj_four(p) is None:
        miss.append("liver_four_proj/{AP,DP,UN,VP}_proj.pkl")
        return False, miss
    return True, []


def _python_prefix(conda_env: str, python_exe: str) -> list[str]:
    """Build the Python command prefix for the selected environment."""
    if conda_env:
        return ["conda", "run", "--no-capture-output", "-n", conda_env, "python"]
    return [python_exe]


def run_cmd(cmd: list[str], *, dry: bool, cwd: str | None = None) -> bool:
    print("[run]", " ".join(cmd), flush=True)
    if dry:
        return True
    try:
        subprocess.check_call(cmd, cwd=cwd)
        return True
    except subprocess.CalledProcessError as e:
        print(f"[run] command failed with exit code {e.returncode}", file=sys.stderr, flush=True)
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description="Initialize, train, and bind HU values for multiple MVI cases")
    ap.add_argument("--root", type=str, required=True, help="Case root directory")
    ap.add_argument(
        "--patients",
        type=str,
        default="",
        help="Comma-separated case IDs; empty selects all ready cases",
    )
    ap.add_argument(
        "--model_name",
        type=str,
        default="result_pipeline",
        help="Model output subdirectory created under each case",
    )
    ap.add_argument(
        "--coarse_iter",
        type=int,
        default=2000,
        help="Number of coarse training iterations",
    )
    ap.add_argument("--n_points", type=int, default=5000, help="Number of initialization points")
    ap.add_argument("--force_init", action="store_true", help="Reinitialize even when the NPY file exists")
    ap.add_argument("--skip_init", action="store_true")
    ap.add_argument("--skip_train", action="store_true")
    ap.add_argument("--skip_bind", action="store_true")
    ap.add_argument("--check", action="store_true", help="Report readiness without running tasks")
    ap.add_argument("--dry_run", action="store_true", help="Print commands without running them")
    ap.add_argument(
        "--gen_proj",
        action="store_true",
        help="Generate four liver projection pickles before initialization",
    )
    ap.add_argument(
        "--ref_proj_pkl",
        type=str,
        default=os.environ.get("X2GS_REF_PROJ_PKL", ""),
        help="Reference geometry pickle; defaults to X2GS_REF_PROJ_PKL",
    )
    ap.add_argument(
        "--no_cleanup_proj",
        action="store_true",
        help="Keep liver_four_proj after successful binding",
    )
    ap.add_argument(
        "--conda_env",
        type=str,
        default=os.environ.get("X2GS_CONDA_ENV", "x2_gaussian_cu128"),
        help="Conda environment used by all pipeline stages",
    )
    ap.add_argument(
        "--python",
        type=str,
        default=sys.executable,
        help="Python executable used with --no_conda",
    )
    ap.add_argument(
        "--no_conda",
        action="store_true",
        help="Use --python directly instead of conda run",
    )
    args = ap.parse_args()

    if args.gen_proj and not (args.ref_proj_pkl or "").strip():
        print("--gen_proj requires --ref_proj_pkl or X2GS_REF_PROJ_PKL.", file=sys.stderr)
        return 1

    # Resolve all entry points relative to this file.
    pipeline_dir = osp.dirname(osp.abspath(__file__))
    repo_root = osp.dirname(pipeline_dir)
    init_py = osp.join(pipeline_dir, "initialize_rads.py")
    train_py = osp.join(repo_root, "train.py")
    bind_py = osp.join(pipeline_dir, "bind_hu4_posttrain.py")
    conda_env = "" if args.no_conda else (args.conda_env or "").strip()
    py_prefix = [args.python] if args.no_conda else _python_prefix(conda_env, args.python)

    root = osp.abspath(args.root)
    ref_pkl = (args.ref_proj_pkl or "").strip()

    # Readiness reporting includes incomplete cases.
    if args.check:
        all_dirs = sorted(x for x in os.listdir(root) if osp.isdir(osp.join(root, x)))
        print(f"root={root}\n")
        for name in all_dirs:
            p = osp.join(root, name)
            core_ok, miss_c = patient_core_ok(p)
            proj_ok = _proj_four(p) is not None
            full_ok = core_ok and proj_ok
            star = "OK " if full_ok else "SKIP"
            parts = []
            if not core_ok:
                parts.append("missing: " + ", ".join(miss_c))
            elif not proj_ok:
                parts.append("missing liver_four_proj; use --gen_proj and --ref_proj_pkl")
            else:
                parts.append("ready")
            print(f"  [{star}] {name}: " + "; ".join(parts))
        if args.patients.strip():
            plist = [x.strip() for x in args.patients.split(",") if x.strip()]
            print("\nSelected --patients:", ", ".join(plist))
        return 0

    if args.patients.strip():
        names = [x.strip() for x in args.patients.split(",") if x.strip()]
    else:
        if args.gen_proj and ref_pkl:
            names = sorted(
                x
                for x in os.listdir(root)
                if osp.isdir(osp.join(root, x)) and patient_core_ok(osp.join(root, x))[0]
            )
        else:
            names = sorted(
                x
                for x in os.listdir(root)
                if osp.isdir(osp.join(root, x)) and patient_readiness(root, x)[0]
            )

    if not names:
        print("No processable cases were selected or found.", file=sys.stderr)
        return 1

    n_unready = 0
    for name in names:
        patient = osp.join(root, name)
        core_ok, miss_c = patient_core_ok(patient)
        if not core_ok:
            print(f"[skip] {name} is not ready: {', '.join(miss_c)}", file=sys.stderr)
            n_unready += 1
            continue

        if not args.gen_proj and _proj_four(patient) is None:
            print(
                f"[skip] {name} is missing liver_four_proj; use --gen_proj --ref_proj_pkl <template.pkl>.",
                file=sys.stderr,
            )
            n_unready += 1
            continue

        if args.gen_proj and ref_pkl:
            print(f"[gen_proj] case: {name}", flush=True)
            if not generate_liver_four_proj(
                pipeline_dir,
                patient,
                ref_pkl,
                py_prefix,
                dry_run=args.dry_run,
            ):
                print(
                    f"[skip] {name}: four-phase projection generation failed; incomplete outputs were removed",
                    file=sys.stderr,
                    flush=True,
                )
                n_unready += 1
                continue

        tup = _proj_four(patient)
        if tup is None:
            if args.dry_run:
                lf = osp.join(patient, "liver_four_proj")
                ap_p = osp.join(lf, "AP_proj.pkl")
                dp_p = osp.join(lf, "DP_proj.pkl")
                un_p = osp.join(lf, "UN_proj.pkl")
                vp_p = osp.join(lf, "VP_proj.pkl")
                naf = vp_p
            else:
                print(f"[skip] {name}: liver_four_proj is incomplete", file=sys.stderr)
                n_unready += 1
                continue
        else:
            ap_p, dp_p, un_p, vp_p = tup
            try:
                naf = naf_path_for_patient(patient)
            except FileNotFoundError as e:
                print(f"[skip] {name}: {e}", file=sys.stderr)
                n_unready += 1
                continue

        source_csv = ",".join([ap_p, dp_p, un_p, vp_p])
        model_path = osp.join(patient, args.model_name)

        seg = _first_seg(patient)
        assert seg is not None

        vp_nrrd = osp.join(patient, "VP.nrrd")
        out_npy = osp.join(patient, "VP_point_cloud.npy")
        out_norm = osp.join(patient, "VP_point_cloud_normalized.npy")

        print(f"\n========== case: {name} ==========", flush=True)

        if not args.skip_init:
            if args.force_init or not osp.isfile(out_norm):
                cmd = [
                    *py_prefix,
                    "-u",
                    init_py,
                    "--nrrd_path",
                    vp_nrrd,
                    "--liver_mask",
                    osp.join(patient, "VP_liver.nrrd"),
                    "--tumor_mask",
                    seg,
                    "--output",
                    out_npy,
                    "--naf_path",
                    naf,
                    "--n_points",
                    str(args.n_points),
                ]
                if not run_cmd(cmd, dry=args.dry_run, cwd=repo_root):
                    print(f"[skip] {name}: initialize_rads failed", file=sys.stderr)
                    n_unready += 1
                    continue
            else:
                print("[init] VP_point_cloud_normalized.npy exists; use --force_init to replace it", flush=True)

        if not args.skip_train:
            os.makedirs(model_path, exist_ok=True)
            cmd = [
                *py_prefix,
                "-u",
                train_py,
                "-s",
                source_csv,
                "-m",
                model_path,
                "--ply_path",
                out_norm,
                "--coarse_iter",
                str(args.coarse_iter),
            ]
            if not run_cmd(cmd, dry=args.dry_run, cwd=repo_root):
                print(f"[skip] {name}: train.py failed", file=sys.stderr)
                n_unready += 1
                continue

        bind_ok = True
        if not args.skip_bind:
            it_dir = osp.join(model_path, "point_cloud", f"iteration_{args.coarse_iter}")
            pkl = osp.join(it_dir, "point_cloud.pickle")
            if not args.dry_run and not osp.isfile(pkl):
                globs = sorted(
                    glob.glob(osp.join(model_path, "point_cloud", "iteration_*", "point_cloud.pickle"))
                )
                if globs:
                    pkl = globs[-1]
                    print(f"[bind] {it_dir} not found; using {pkl}", flush=True)
                else:
                    print(
                        f"[skip] {name}: point_cloud.pickle not found under {model_path}",
                        file=sys.stderr,
                        flush=True,
                    )
                    n_unready += 1
                    continue

            out_hu = osp.join(osp.dirname(pkl), "point_cloud_with_hu4.pickle")
            cmd = [
                *py_prefix,
                "-u",
                bind_py,
                "--pickle_path",
                pkl,
                "--naf_path",
                naf,
                "--ref_nrrd",
                vp_nrrd,
                "--ap_path",
                osp.join(patient, "AP.nrrd"),
                "--un_path",
                osp.join(patient, "UN.nrrd"),
                "--vp_path",
                vp_nrrd,
                "--dp_path",
                osp.join(patient, "DP.nrrd"),
                "--save_voxel_idx",
                "--out_pickle",
                out_hu,
            ]
            bind_ok = run_cmd(cmd, dry=args.dry_run, cwd=repo_root)
            if not bind_ok:
                print(f"[skip] {name}: bind_hu4_posttrain failed", file=sys.stderr)
                n_unready += 1
                continue

        if (
            args.gen_proj
            and ref_pkl
            and not args.no_cleanup_proj
            and not args.skip_bind
            and bind_ok
            and not args.dry_run
        ):
            cleanup_liver_four_proj_keep_naf(patient, dry_run=False)

    print(f"\nCompleted. Skipped {n_unready} unready cases.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
