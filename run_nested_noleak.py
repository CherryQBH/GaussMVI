#!/usr/bin/env python3
"""Run strict nested-CV evaluation for the SPT and hotspot method."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "classification"))
sys.path.insert(0, str(REPO_ROOT / "mvi_pipeline"))

import train_mvi_serial_transformer_select2_loss_exp as spt  # noqa: E402
import run_spt_hotspot_markerbank as hotspot  # noqa: E402
from memory_bank import memory_scores, select_marker_specs  # noqa: E402


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_args(cli: argparse.Namespace, out_dir: Path, seed: int) -> SimpleNamespace:
    return SimpleNamespace(
        max_tumor=cli.max_tumor,
        max_ring=cli.max_ring,
        batch_size=cli.batch_size,
        num_workers=cli.num_workers,
        model_dim=cli.model_dim,
        spt_ablation="full",
        lr=cli.lr,
        weight_decay=cli.weight_decay,
        epochs=cli.max_epochs,
        seed=seed,
        loss="bce",
        focal_alpha=-1.0,
        focal_gamma=2.0,
        best_metric="auc_acc",
        out_dir=str(out_dir),
    )


def hotspot_args(cli: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        max_tumor=cli.max_tumor,
        max_ring=cli.max_ring,
        top_pct=0.16,
        hotspot_mode="model",
        max_clusters_per_region=6,
        min_top_points=8,
        min_cluster_points=3,
        max_markers=20,
        min_marker_auc=0.58,
    )


def training_weight(rows) -> float:
    y = np.asarray([r.label for r in rows], dtype=int)
    return float(max(1, int((y == 0).sum())) / max(1, int((y == 1).sum())))


def fit_inner(train_rows, val_rows, cli, device, out_dir: Path, seed: int, fold_tag: int):
    pred_path = out_dir / "inner_predictions.csv"
    meta_path = out_dir / "inner_meta.json"
    ckpt_path = out_dir / f"mvi_spt_fold{fold_tag}.pt"
    if pred_path.exists() and meta_path.exists() and ckpt_path.exists():
        return pd.read_csv(pred_path), json.loads(meta_path.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_all(seed)
    a = train_args(cli, out_dir, seed)
    result = spt.run_fold(train_rows, val_rows, a, device, training_weight(train_rows), fold_tag)
    records = []
    for row in val_rows:
        y_key = f"oof/{row.patient_id}/y"
        p_key = f"oof/{row.patient_id}/p"
        if y_key in result and p_key in result:
            records.append({"patient_id": row.patient_id, "label": int(result[y_key]), "prob_spt": result[p_key]})
    pred = pd.DataFrame(records)
    pred.to_csv(pred_path, index=False)
    meta = {"best_epoch": int(result["best_epoch"]), "auc": result["auc"], "acc": result["acc"]}
    meta_path.write_text(json.dumps(meta, indent=2))
    return pred, meta


def load_model(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = spt.SingleBranchSPT(
        int(ckpt["in_dim"]),
        int(ckpt["model_dim"]),
        ckpt.get("spt_ablation", "full"),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def memory_predictions(train_rows, val_rows, model, cli, device, seed: int, fold_tag: int, out_dir: Path):
    out_path = out_dir / "inner_memory.csv"
    if out_path.exists():
        return pd.read_csv(out_path)
    hargs = hotspot_args(cli)
    clusters = []
    for split, rows in (("train", train_rows), ("val", val_rows)):
        for row in rows:
            clusters.extend(hotspot.cluster_rows_for_patient(row, model, device, seed, fold_tag, split, hargs))
    cdf = pd.DataFrame(clusters)
    train_c = cdf[cdf["split"] == "train"].copy()
    val_c = cdf[cdf["split"] == "val"].copy()
    markers = select_marker_specs(train_c, hargs.max_markers, hargs.min_marker_auc)
    val_mem = memory_scores(train_c, val_c, markers)
    train_mem = memory_scores(train_c, train_c, markers)
    finite = train_mem["memory_margin"].to_numpy(dtype=float)
    finite = finite[np.isfinite(finite)]
    lo = float(finite.min()) if finite.size else -1.0
    hi = float(finite.max()) if finite.size else 1.0
    margin = val_mem["memory_margin"].to_numpy(dtype=float)
    val_mem["memory_norm"] = 0.5 if hi <= lo else np.clip((margin - lo) / (hi - lo), 0.0, 1.0)
    val_mem["memory_train_min"] = lo
    val_mem["memory_train_max"] = hi
    out_dir.mkdir(parents=True, exist_ok=True)
    cdf.to_csv(out_dir / "hotspot_clusters.csv", index=False)
    markers.to_csv(out_dir / "markers_train_only.csv", index=False)
    val_mem.to_csv(out_path, index=False)
    return val_mem


def select_alpha_threshold(inner: pd.DataFrame, max_alpha: float, alpha_steps: int):
    y = inner["label"].to_numpy(dtype=int)
    spt_prob = inner["prob_spt"].to_numpy(dtype=float)
    mem_prob = inner["memory_norm"].fillna(0.5).to_numpy(dtype=float)
    best = None
    rows = []
    for alpha in np.linspace(0.0, max_alpha, alpha_steps):
        score = (1.0 - alpha) * spt_prob + alpha * mem_prob
        result = hotspot.eval_binary(y, score, f"alpha_{alpha:.3f}")
        result["alpha"] = float(alpha)
        rows.append(result)
        key = (result["acc"], result["auc"], result["balanced_acc"], result["f1"])
        if best is None or key > best[0]:
            best = (key, result)
    return best[1], pd.DataFrame(rows)


def fit_fixed(train_rows, test_rows, cli, device, out_dir: Path, seed: int, epochs: int):
    pred_path = out_dir / "outer_spt_predictions.csv"
    ckpt_path = out_dir / "outer_fixed_epoch.pt"
    if pred_path.exists() and ckpt_path.exists():
        return pd.read_csv(pred_path), load_model(ckpt_path, device)
    seed_all(seed)
    a = train_args(cli, out_dir, seed)
    ds_tr = spt.MVIPointCloudDataset(
        train_rows, max_tumor=a.max_tumor, max_ring=a.max_ring, training=True, seed=seed
    )
    ds_te = spt.MVIPointCloudDataset(
        test_rows, max_tumor=a.max_tumor, max_ring=a.max_ring, training=False, seed=seed
    )
    train_loader = DataLoader(ds_tr, batch_size=a.batch_size, shuffle=True, num_workers=a.num_workers, collate_fn=spt.collate_mvi)
    test_loader = DataLoader(ds_te, batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers, collate_fn=spt.collate_mvi)
    in_dim = int(ds_tr[0]["point_feats"].shape[1])
    model = spt.SingleBranchSPT(in_dim, a.model_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cli.max_epochs))
    pw = torch.tensor([training_weight(train_rows)], dtype=torch.float32, device=device)
    for epoch in range(epochs):
        loss = spt.train_epoch(model, train_loader, opt, device, pw, a)
        sched.step()
        print(f"[outer-fit] epoch={epoch + 1}/{epochs} loss={loss:.6f}", flush=True)
    prob, label, ids = spt.eval_epoch(model, test_loader, device)
    pred = pd.DataFrame({"patient_id": ids, "label": label.astype(int), "prob_spt": prob})
    out_dir.mkdir(parents=True, exist_ok=True)
    pred.to_csv(pred_path, index=False)
    torch.save({"model": model.state_dict(), "in_dim": in_dim, "model_dim": a.model_dim, "fixed_epoch": epochs, "architecture": "single_branch_spt", "spt_ablation": "full"}, ckpt_path)
    return pred, model


def metrics(y, prob, pred):
    return {
        "n": int(len(y)),
        "auc": float(roc_auc_score(y, prob)),
        "acc": float(accuracy_score(y, pred)),
        "balanced_acc": float(balanced_accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--outer_folds", type=int, default=5)
    ap.add_argument("--inner_folds", type=int, default=4)
    ap.add_argument("--max_epochs", type=int, default=80)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--model_dim", type=int, default=128)
    ap.add_argument("--max_tumor", type=int, default=2500)
    ap.add_argument("--max_ring", type=int, default=2500)
    ap.add_argument("--max_alpha", type=float, default=0.5)
    ap.add_argument("--alpha_steps", type=int, default=101)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--num_workers", type=int, default=0)
    cli = ap.parse_args()
    if cli.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    cli.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(cli.device)
    rows = spt.load_manifest(str(cli.manifest))
    y_all = np.asarray([r.label for r in rows], dtype=int)
    outer_cv = StratifiedKFold(cli.outer_folds, shuffle=True, random_state=cli.seed)
    all_outer = []
    for outer, (outer_tr_idx, outer_te_idx) in enumerate(outer_cv.split(np.zeros(len(rows)), y_all)):
        outer_dir = cli.out_dir / f"outer_{outer}"
        final_path = outer_dir / "outer_predictions.csv"
        if final_path.exists():
            print(f"[resume] outer={outer}", flush=True)
            all_outer.append(pd.read_csv(final_path))
            continue
        outer_train = [rows[i] for i in outer_tr_idx]
        outer_test = [rows[i] for i in outer_te_idx]
        y_train = np.asarray([r.label for r in outer_train], dtype=int)
        inner_cv = StratifiedKFold(cli.inner_folds, shuffle=True, random_state=cli.seed + outer + 1)
        inner_tables, inner_epochs = [], []
        for inner, (tr_idx, va_idx) in enumerate(inner_cv.split(np.zeros(len(outer_train)), y_train)):
            inner_dir = outer_dir / f"inner_{inner}"
            train_rows = [outer_train[i] for i in tr_idx]
            val_rows = [outer_train[i] for i in va_idx]
            fold_tag = inner
            fold_seed = cli.seed + outer * 100 + inner
            pred, meta = fit_inner(train_rows, val_rows, cli, device, inner_dir, fold_seed, fold_tag)
            model = load_model(inner_dir / f"mvi_spt_fold{fold_tag}.pt", device)
            mem = memory_predictions(train_rows, val_rows, model, cli, device, fold_seed, fold_tag, inner_dir)
            inner_tables.append(pred.merge(mem[["patient_id", "label", "memory_margin", "memory_norm"]], on=["patient_id", "label"], how="inner"))
            inner_epochs.append(int(meta["best_epoch"]))
        inner_oof = pd.concat(inner_tables, ignore_index=True)
        inner_oof.to_csv(outer_dir / "inner_oof_for_selection.csv", index=False)
        selected, search = select_alpha_threshold(inner_oof, cli.max_alpha, cli.alpha_steps)
        search.to_csv(outer_dir / "inner_alpha_threshold_search.csv", index=False)
        fixed_epoch = max(1, int(np.median(inner_epochs) + 0.5))
        selection = {"outer_fold": outer, "inner_best_epochs": inner_epochs, "fixed_epoch": fixed_epoch, "alpha": selected["alpha"], "threshold": selected["threshold"], "inner_metrics": selected}
        (outer_dir / "selection.json").write_text(json.dumps(selection, indent=2))
        outer_spt, outer_model = fit_fixed(outer_train, outer_test, cli, device, outer_dir, cli.seed + outer * 1000, fixed_epoch)
        outer_mem = memory_predictions(outer_train, outer_test, outer_model, cli, device, cli.seed + outer * 1000, outer, outer_dir / "outer_memory")
        final = outer_spt.merge(outer_mem[["patient_id", "label", "memory_margin", "memory_norm", "memory_train_min", "memory_train_max"]], on=["patient_id", "label"], how="inner")
        final["outer_fold"] = outer
        final["selected_epoch"] = fixed_epoch
        final["selected_alpha"] = float(selected["alpha"])
        final["selected_threshold"] = float(selected["threshold"])
        final["prob_final"] = (1.0 - final["selected_alpha"]) * final["prob_spt"] + final["selected_alpha"] * final["memory_norm"].fillna(0.5)
        final["pred_final"] = (final["prob_final"] >= final["selected_threshold"]).astype(int)
        final.to_csv(final_path, index=False)
        all_outer.append(final)
    oof = pd.concat(all_outer, ignore_index=True).sort_values("patient_id")
    oof.to_csv(cli.out_dir / "nested_oof_predictions.csv", index=False)
    summary = metrics(oof["label"].to_numpy(int), oof["prob_final"].to_numpy(float), oof["pred_final"].to_numpy(int))
    summary.update({"outer_folds": cli.outer_folds, "inner_folds": cli.inner_folds, "selection": "inner-only epoch/alpha/threshold; outer test sealed", "memory_normalization": "outer-train-only minmax"})
    (cli.out_dir / "nested_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
