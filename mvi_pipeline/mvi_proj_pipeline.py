"""
Generate four liver projections and optionally clean their large intermediates.

Compact geometry is preserved in VP_naf_geometry.pkl for later initialization
and HU binding; retraining requires regenerating the projections.
"""
from __future__ import annotations

import os
import os.path as osp
import pickle
import shutil
import subprocess
import sys

NAF_GEOMETRY_KEYS = ("nVoxel", "dVoxel", "offOrigin")


def naf_path_for_patient(patient_dir: str) -> str:
    """Return full VP projection geometry or the compact fallback."""
    full = osp.join(patient_dir, "liver_four_proj", "VP_proj.pkl")
    if osp.isfile(full):
        return full
    mini = osp.join(patient_dir, "VP_naf_geometry.pkl")
    if osp.isfile(mini):
        return mini
    raise FileNotFoundError(
        f"NAF geometry not found at {full} or {mini}"
    )


def extract_vp_naf_geometry(vp_proj_path: str, out_path: str) -> None:
    with open(vp_proj_path, "rb") as f:
        data = pickle.load(f)
    out = {}
    for k in NAF_GEOMETRY_KEYS:
        if k not in data:
            raise KeyError(f"{vp_proj_path} lacks required geometry key {k}")
        out[k] = data[k]
    d = osp.dirname(out_path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[mvi_proj] wrote compact geometry: {out_path} ({list(out.keys())})", flush=True)


def generate_liver_four_proj(
    repo_root: str,
    patient_dir: str,
    ref_pickle_path: str,
    py_prefix: list[str],
    *,
    liver_mask_name: str = "VP_liver.nrrd",
    dry_run: bool = False,
) -> bool:
    """Generate AP/DP/UN/VP projection pickles under liver_four_proj.

    Return False and remove partial outputs when any phase fails.
    """
    out_dir = osp.join(patient_dir, "liver_four_proj")

    def _cleanup_partial() -> None:
        if osp.isdir(out_dir):
            shutil.rmtree(out_dir, ignore_errors=True)

    try:
        if not osp.isfile(ref_pickle_path):
            print(f"[mvi_proj] skip: reference template not found: {ref_pickle_path}", file=sys.stderr, flush=True)
            return False

        phases = [
            ("AP", "AP.nrrd", "AP_proj.pkl"),
            ("DP", "DP.nrrd", "DP_proj.pkl"),
            ("UN", "UN.nrrd", "UN_proj.pkl"),
            ("VP", "VP.nrrd", "VP_proj.pkl"),
        ]
        script = osp.join(repo_root, "get_liver_proj.py")
        if not osp.isfile(script):
            print(f"[mvi_proj] skip: script not found: {script}", file=sys.stderr, flush=True)
            return False

        mask = osp.join(patient_dir, liver_mask_name)
        if not osp.isfile(mask):
            print(f"[mvi_proj] skip: liver mask not found: {mask}", file=sys.stderr, flush=True)
            return False

        for tag, ct_name, pkl_name in phases:
            ct = osp.join(patient_dir, ct_name)
            if not osp.isfile(ct):
                print(f"[mvi_proj] skip: {tag} CT not found: {ct}", file=sys.stderr, flush=True)
                return False
            out_pkl = osp.join(out_dir, pkl_name)
            cmd = [
                *py_prefix,
                "-u",
                script,
                "--ct",
                ct,
                "--mask",
                mask,
                "--ref",
                ref_pickle_path,
                "--out",
                out_pkl,
            ]
            print("[mvi_proj]", " ".join(cmd), flush=True)
            if dry_run:
                continue
            if tag == "AP":
                if osp.isdir(out_dir):
                    shutil.rmtree(out_dir)
                os.makedirs(out_dir, exist_ok=True)
            try:
                subprocess.check_call(cmd)
            except subprocess.CalledProcessError as e:
                print(
                    f"[mvi_proj] projection failed: phase={tag} ct={ct} exit={e.returncode}",
                    file=sys.stderr,
                    flush=True,
                )
                _cleanup_partial()
                return False
    except Exception as e:
        print(f"[mvi_proj] error: {e}", file=sys.stderr, flush=True)
        _cleanup_partial()
        return False

    return True


def cleanup_liver_four_proj_keep_naf(
    patient_dir: str,
    *,
    dry_run: bool = False,
) -> None:
    """
    Write VP_naf_geometry.pkl before removing liver_four_proj.
    Do nothing when the projection directory no longer exists.
    """
    vp_proj = osp.join(patient_dir, "liver_four_proj", "VP_proj.pkl")
    if not osp.isfile(vp_proj):
        if osp.isdir(osp.join(patient_dir, "liver_four_proj")):
            print(f"[mvi_proj] warning: VP_proj.pkl missing; keeping {patient_dir}", flush=True)
        return
    geo_out = osp.join(patient_dir, "VP_naf_geometry.pkl")
    if dry_run:
        print(f"[mvi_proj] dry run: would write {geo_out} and remove liver_four_proj", flush=True)
        return
    extract_vp_naf_geometry(vp_proj, geo_out)
    lf = osp.join(patient_dir, "liver_four_proj")
    shutil.rmtree(lf)
    print(f"[mvi_proj] removed directory: {lf}", flush=True)
