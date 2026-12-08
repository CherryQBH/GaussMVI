#!/usr/bin/env python3
"""Train and evaluate the Serialized Patch Transformer MVI classifier.

The manifest must contain patient_id, pickle_path, and binary label columns.
Each pickle must contain xyz and the four HU arrays: hu_ap, hu_un, hu_vp,
and hu_dp. Optional region_flag values identify tumor (1) and ring (2) points.

The main anonymous evaluation entry point is run_nested_noleak.py.
"""

from __future__ import annotations

import argparse
import csv
import os
import os.path as osp
import pickle
import random
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
except ImportError as e:
    raise SystemExit(
        "PyTorch is required. Install a CUDA-compatible PyTorch build before running this script."
    ) from e

from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold


@dataclass
class ManifestRow:
    patient_id: str
    pickle_path: str
    label: int


def load_manifest(path: str) -> list[ManifestRow]:
    rows: list[ManifestRow] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for rr in reader:
            pid = (rr.get("patient_id") or rr.get("id") or "").strip()
            pkl = (rr.get("pickle_path") or rr.get("pickle") or "").strip()
            lab_s = (rr.get("label") or rr.get("mvi") or "").strip()
            if not pid or not pkl or lab_s == "":
                continue
            if not osp.isfile(pkl):
                continue
            try:
                lab = int(float(lab_s))
            except ValueError:
                continue
            if lab not in (0, 1):
                continue
            rows.append(ManifestRow(patient_id=pid, pickle_path=pkl, label=lab))
    return rows


def _load_pickle_cloud(path: str) -> dict[str, Any]:
    with open(path, "rb") as f:
        return pickle.load(f)


def _to_numpy_1d(pkl_path: str, name: str, d: dict[str, Any], n_expect: int) -> np.ndarray:
    if name not in d:
        raise KeyError(f"{pkl_path} is missing required key '{name}'")
    x = np.asarray(d[name], dtype=np.float32).reshape(-1)
    if x.size != n_expect:
        raise ValueError(f"{pkl_path}: {name} length {x.size} != N={n_expect}")
    return x


def build_point_arrays(pkl_path: str) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Returns:
      feats (N, F): AP,UN,VP,DP,EER,LER, rel_xyz(3) [, density]
      region: (N,) int64 with 1=tumor, 2=ring, or None if absent
    """
    d = _load_pickle_cloud(pkl_path)

    if "xyz" not in d:
        raise KeyError(f"{pkl_path} is missing required key 'xyz'")
    xyz = np.asarray(d["xyz"], dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"{pkl_path} xyz must have shape (N, 3), got {xyz.shape}")
    n = xyz.shape[0]
    if n == 0:
        return np.zeros((0, 10), dtype=np.float32), None

    hu_ap = _to_numpy_1d(pkl_path, "hu_ap", d, n)
    hu_un = _to_numpy_1d(pkl_path, "hu_un", d, n)
    hu_vp = _to_numpy_1d(pkl_path, "hu_vp", d, n)
    hu_dp = _to_numpy_1d(pkl_path, "hu_dp", d, n)

    eer = (hu_ap - hu_un).astype(np.float32)
    ler = (hu_vp - hu_ap).astype(np.float32)

    c = xyz.mean(axis=0, keepdims=True)
    rel = (xyz - c).astype(np.float32)
    scale = float(np.max(np.linalg.norm(rel, axis=1)) + 1e-6)
    rel = rel / scale

    parts = [hu_ap[:, None], hu_un[:, None], hu_vp[:, None], hu_dp[:, None], eer[:, None], ler[:, None], rel]

    # Optional tumor distance channels (recommended when using tumor+ring5mm subset pickles)
    if "dist_to_tumor_mm" in d:
        dist = _to_numpy_1d(pkl_path, "dist_to_tumor_mm", d, n)
        # scale to ~[0,1] (ring is 0..5mm; tumor points usually 0)
        dist_s = np.clip(dist / 5.0, 0.0, 2.0).astype(np.float32)
        parts.append(dist_s[:, None])
    if "signed_dist_mm" in d:
        sdist = _to_numpy_1d(pkl_path, "signed_dist_mm", d, n)
        # scale to ~[-1,1] for +/-5mm neighborhood; allow a bit of slack
        sdist_s = np.clip(sdist / 5.0, -2.0, 2.0).astype(np.float32)
        parts.append(sdist_s[:, None])
    if "density" in d:
        den = np.asarray(d["density"], dtype=np.float32).reshape(n, -1)
        if den.shape[1] >= 1:
            parts.append(den[:, :1])
    feats = np.concatenate(parts, axis=1).astype(np.float32)

    region = None
    if "region_flag" in d:
        region = np.asarray(d["region_flag"], dtype=np.int64).reshape(-1)
        if region.size != n:
            raise ValueError("region_flag length does not match xyz")
    return feats, region


class MVIPointCloudDataset(Dataset):
    def __init__(
        self,
        rows: list[ManifestRow],
        *,
        max_tumor: int,
        max_ring: int,
        training: bool,
        seed: int,
    ) -> None:
        self.rows = rows
        self.max_tumor = max_tumor
        self.max_ring = max_ring
        self.training = training
        self.seed = seed
        self._valid_indices: list[int] = []
        for i, r in enumerate(rows):
            try:
                feats, _ = build_point_arrays(r.pickle_path)
            except (KeyError, ValueError, OSError) as e:
                print(f"[dataset] skipping invalid sample {r.patient_id}: {e}", file=sys.stderr)
                continue
            if feats.shape[0] == 0:
                print(f"[dataset] skipping empty point cloud {r.patient_id}: {r.pickle_path}", file=sys.stderr)
                continue
            self._valid_indices.append(i)

    def __len__(self) -> int:
        return len(self._valid_indices)

    def _subsample(self, idx: np.ndarray, rng: random.Random, cap: int) -> np.ndarray:
        if idx.size == 0:
            return idx
        if idx.size <= cap:
            return idx
        if self.training:
            positions = np.array(rng.sample(range(idx.size), cap), dtype=np.int64)
            return idx[positions]
        # eval: deterministic stride
        step = max(1, idx.size // cap)
        return idx[::step][:cap]

    def __getitem__(self, j: int) -> dict[str, Any]:
        i = self._valid_indices[j]
        r = self.rows[i]
        rng = random.Random(self.seed + i * 1000003 + (j if self.training else 0))
        feats, region = build_point_arrays(r.pickle_path)
        n = feats.shape[0]
        if region is None:
            tum_idx = np.arange(n, dtype=np.int64)
            ring_idx = np.empty(0, dtype=np.int64)
        else:
            tum_idx = np.nonzero(region == 1)[0].astype(np.int64)
            ring_idx = np.nonzero(region == 2)[0].astype(np.int64)

        tum_idx = self._subsample(tum_idx, rng, self.max_tumor)
        ring_idx = self._subsample(ring_idx, rng, self.max_ring)
        point_idx = np.concatenate([tum_idx, ring_idx]).astype(np.int64)
        point_feats = feats[point_idx] if point_idx.size else np.zeros((0, feats.shape[1]), dtype=np.float32)

        return {
            "point_feats": torch.from_numpy(point_feats),
            "label": torch.tensor(float(r.label), dtype=torch.float32),
            "patient_id": r.patient_id,
            "feat_dim": feats.shape[1],
        }


def collate_mvi(batch: list[dict[str, Any]]) -> dict[str, Any]:
    feat_dim = int(batch[0]["feat_dim"])
    b = len(batch)
    n_points = max(1, max(int(x["point_feats"].shape[0]) for x in batch))

    point_pad = torch.zeros(b, n_points, feat_dim, dtype=torch.float32)
    point_mask = torch.zeros(b, n_points, dtype=torch.bool)
    labels = torch.zeros(b, 1, dtype=torch.float32)

    for bi, item in enumerate(batch):
        pf = item["point_feats"]
        if pf.shape[0] > 0:
            point_pad[bi, : pf.shape[0]] = pf
            point_mask[bi, : pf.shape[0]] = True
        labels[bi, 0] = item["label"]

    return {
        "point_feats": point_pad,
        "point_mask": point_mask,
        "label": labels,
        "patient_ids": [item["patient_id"] for item in batch],
    }



class SerializedPatchTransformer(nn.Module):
    """Serialize points, aggregate patch statistics, and encode patch tokens."""

    def __init__(self, in_dim: int, out_dim: int = 128, num_tokens: int = 128, depth: int = 3, heads: int = 4, ablation: str = 'full') -> None:
        super().__init__()
        self.in_dim = in_dim
        self.num_tokens = num_tokens
        self.ablation = ablation
        token_in = in_dim * 4
        self.token_proj = nn.Sequential(
            nn.Linear(token_in, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )
        self.cls = nn.Parameter(torch.zeros(1, 1, out_dim))
        self.pos = nn.Parameter(torch.zeros(1, num_tokens + 1, out_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=out_dim,
            nhead=heads,
            dim_feedforward=out_dim * 4,
            dropout=0.15,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.out_norm = nn.LayerNorm(out_dim)
        self.null_vec = nn.Parameter(torch.zeros(1, out_dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)

    def _order(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        coord = x[..., 6:9] if x.shape[-1] >= 9 else x[..., : min(3, x.shape[-1])]
        if coord.shape[-1] < 3:
            coord = F.pad(coord, (0, 3 - coord.shape[-1]))
        valid = mask.unsqueeze(-1)
        cmin = coord.masked_fill(~valid, float('inf')).amin(dim=1, keepdim=True)
        cmax = coord.masked_fill(~valid, -float('inf')).amax(dim=1, keepdim=True)
        coord = (coord - cmin) / (cmax - cmin).clamp_min(1e-6)
        # Lexicographic spatial serialization, PTv3/PointMamba-style but dependency-free.
        score = coord[..., 0] + 1024.0 * coord[..., 1] + 1048576.0 * coord[..., 2]
        score = score.masked_fill(~mask, float('inf'))
        return torch.argsort(score, dim=1)

    def _patch_tokens(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, n, c = x.shape
        if self.ablation == 'no_serialization':
            order = torch.arange(n, device=x.device).unsqueeze(0).expand(b, -1)
        else:
            order = self._order(x, mask)
        xs = torch.gather(x, 1, order.unsqueeze(-1).expand(-1, -1, c))
        ms = torch.gather(mask, 1, order)
        feats = []
        valids = []
        for ti in range(self.num_tokens):
            a = (ti * n) // self.num_tokens
            z = ((ti + 1) * n) // self.num_tokens
            seg = xs[:, a:z]
            sm = ms[:, a:z]
            if seg.shape[1] == 0:
                feats.append(torch.zeros(b, c * 4, device=x.device, dtype=x.dtype))
                valids.append(torch.zeros(b, device=x.device, dtype=torch.bool))
                continue
            m = sm.unsqueeze(-1)
            valid = m.to(x.dtype)
            cnt = valid.sum(dim=1).clamp_min(1.0)
            mean = (seg * valid).sum(dim=1) / cnt
            var = (((seg - mean.unsqueeze(1)) * valid) ** 2).sum(dim=1) / cnt
            std = torch.sqrt(var.clamp_min(1e-8))
            neg_inf = torch.finfo(x.dtype).min / 4
            pos_inf = torch.finfo(x.dtype).max / 4
            mx = seg.masked_fill(~m, neg_inf).max(dim=1).values
            mn = seg.masked_fill(~m, pos_inf).min(dim=1).values
            alive = sm.any(dim=1)
            stat = torch.cat([mean, std, mn, mx], dim=1)
            if (~alive).any():
                stat = stat.clone()
                stat[~alive] = 0
            feats.append(stat)
            valids.append(alive)
        return torch.stack(feats, dim=1), torch.stack(valids, dim=1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        if self.ablation == 'no_patch':
            m = mask.unsqueeze(-1)
            valid = m.to(x.dtype)
            cnt = valid.sum(dim=1).clamp_min(1.0)
            mean = (x * valid).sum(dim=1) / cnt
            var = (((x - mean.unsqueeze(1)) * valid) ** 2).sum(dim=1) / cnt
            std = torch.sqrt(var.clamp_min(1e-8))
            neg_inf = torch.finfo(x.dtype).min / 4
            pos_inf = torch.finfo(x.dtype).max / 4
            mx = x.masked_fill(~m, neg_inf).max(dim=1).values
            mn = x.masked_fill(~m, pos_inf).min(dim=1).values
            stat = torch.cat([mean, std, mn, mx], dim=1)
            stat = torch.where(mask.any(dim=1, keepdim=True), stat, torch.zeros_like(stat))
            cls_out = self.out_norm(self.token_proj(stat))
        else:
            tok_raw, tok_valid = self._patch_tokens(x, mask)
            tok = self.token_proj(tok_raw)
            if self.ablation == 'no_transformer':
                tok = tok + self.pos[:, 1 : tok.shape[1] + 1]
                valid = tok_valid.unsqueeze(-1).to(tok.dtype)
                cls_out = self.out_norm((tok * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0))
            else:
                cls = self.cls.expand(b, -1, -1)
                seq = torch.cat([cls, tok], dim=1)
                if self.ablation != 'no_positional':
                    seq = seq + self.pos[:, : tok.shape[1] + 1]
                pad = torch.cat([torch.zeros(b, 1, device=x.device, dtype=torch.bool), ~tok_valid], dim=1)
                seq = self.encoder(seq, src_key_padding_mask=pad)
                cls_out = self.out_norm(seq[:, 0])
        dead = ~mask.any(dim=1)
        if dead.any():
            cls_out = cls_out.clone()
            cls_out[dead] = self.null_vec.expand(dead.sum().item(), -1)
        return cls_out


class SingleBranchSPT(nn.Module):
    """Single serialized patch Transformer over merged tumor and ring points."""

    def __init__(self, in_dim: int, model_dim: int = 128, spt_ablation: str = 'full') -> None:
        super().__init__()
        self.encoder = SerializedPatchTransformer(in_dim, out_dim=model_dim, ablation=spt_ablation)
        self.head = nn.Sequential(
            nn.LayerNorm(model_dim),
            nn.Linear(model_dim, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        z = self.encoder(batch['point_feats'], batch['point_mask'])
        return self.head(z)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    pos_weight: torch.Tensor,
    args: argparse.Namespace,
) -> float:
    model.train()
    total_loss = 0.0
    n_steps = 0
    for batch in loader:
        for k in ("point_feats", "point_mask", "label"):
            batch[k] = batch[k].to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch).squeeze(-1)
        target = batch["label"].squeeze(-1)
        if args.loss == "focal":
            bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
            prob = torch.sigmoid(logits)
            pt = torch.where(target > 0.5, prob, 1.0 - prob).clamp(1e-6, 1.0 - 1e-6)
            alpha_pos = float(args.focal_alpha)
            alpha_t = torch.where(target > 0.5, torch.full_like(target, alpha_pos), torch.full_like(target, 1.0 - alpha_pos))
            loss = (alpha_t * ((1.0 - pt) ** float(args.focal_gamma)) * bce).mean()
        else:
            loss = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        total_loss += float(loss.item())
        n_steps += 1
    return total_loss / max(n_steps, 1)


@torch.no_grad()
def eval_epoch(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    model.eval()
    probs: list[float] = []
    labels: list[float] = []
    ids: list[str] = []
    for batch in loader:
        for k in ("point_feats", "point_mask", "label"):
            batch[k] = batch[k].to(device)
        logits = model(batch).squeeze(-1)
        p = torch.sigmoid(logits).cpu().numpy().tolist()
        y = batch["label"].squeeze(-1).cpu().numpy().tolist()
        probs.extend(p)
        labels.extend(y)
        ids.extend(list(batch["patient_ids"]))
    return np.asarray(probs, dtype=np.float64), np.asarray(labels, dtype=np.float64), ids


def run_fold(
    train_rows: list[ManifestRow],
    val_rows: list[ManifestRow],
    args: argparse.Namespace,
    device: torch.device,
    pos_weight: float,
    fold_id: int,
) -> dict[str, float]:
    ds_tr = MVIPointCloudDataset(
        train_rows,
        max_tumor=args.max_tumor,
        max_ring=args.max_ring,
        training=True,
        seed=args.seed + fold_id * 17,
    )
    ds_va = MVIPointCloudDataset(
        val_rows,
        max_tumor=args.max_tumor,
        max_ring=args.max_ring,
        training=False,
        seed=args.seed,
    )
    if len(ds_tr) < 2 or len(ds_va) < 1:
        print(f"[fold {fold_id}] too few train/val samples; skip", file=sys.stderr)
        return {"auc": float("nan"), "acc": float("nan"), "best_epoch": -1.0}

    # infer feat dim
    probe = ds_tr[0]
    in_dim = int(probe["point_feats"].shape[1])

    loader_tr = DataLoader(
        ds_tr,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_mvi,
        drop_last=False,
    )
    loader_va = DataLoader(
        ds_va,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_mvi,
        drop_last=False,
    )

    model = SingleBranchSPT(in_dim=in_dim, model_dim=args.model_dim, spt_ablation=args.spt_ablation).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    pw = torch.tensor([pos_weight], dtype=torch.float32, device=device)
    best_score = -1.0
    best_state = None
    best_ep = 0

    for ep in range(args.epochs):
        train_epoch(model, loader_tr, opt, device, pw, args)
        sched.step()
        pv, yv, _ids = eval_epoch(model, loader_va, device)
        if len(np.unique(yv)) >= 2:
            auc = float(roc_auc_score(yv, pv))
            bal_acc = float(balanced_accuracy_score(yv, (pv >= 0.5).astype(np.int64)))
        else:
            auc = float("nan")
            bal_acc = 0.0
        acc = float(accuracy_score(yv, (pv >= 0.5).astype(np.int64)))
        auc_score = auc if not np.isnan(auc) else acc
        if args.best_metric == "acc":
            score = acc
        elif args.best_metric == "balanced_acc":
            score = bal_acc
        elif args.best_metric == "auc_acc":
            score = auc_score + acc
        elif args.best_metric == "auc_balanced_acc":
            score = auc_score + bal_acc
        else:
            score = auc_score
        if score >= best_score:
            best_score = score
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_ep = ep + 1

    if best_state is not None:
        model.load_state_dict(best_state)
    pv, yv, ids = eval_epoch(model, loader_va, device)
    if len(np.unique(yv)) >= 2:
        auc = float(roc_auc_score(yv, pv))
    else:
        auc = float("nan")
    acc = float(accuracy_score(yv, (pv >= 0.5).astype(np.int64)))

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt = osp.join(args.out_dir, f"mvi_spt_fold{fold_id}.pt")
    torch.save(
        {
            "model": model.state_dict(),
            "in_dim": in_dim,
            "model_dim": args.model_dim,
            "best_epoch": best_ep,
            "auc": auc,
            "acc": acc,
            "best_metric": args.best_metric,
            "architecture": "single_branch_spt",
            "spt_ablation": args.spt_ablation,
        },
        ckpt,
    )
    # Return validation OOF predictions for summary writing.
    out = {"auc": auc, "acc": acc, "best_epoch": float(best_ep)}
    for pid, yy, pp in zip(ids, yv.tolist(), pv.tolist()):
        out[f"oof/{pid}/y"] = float(yy)
        out[f"oof/{pid}/p"] = float(pp)
    return out


def _parse_threshold_grid(s: str) -> np.ndarray:
    parts = [p.strip() for p in s.split(",") if p.strip()]
    vals = [float(x) for x in parts]
    arr = np.array(vals, dtype=np.float64)
    arr = np.clip(arr, 1e-6, 1.0 - 1e-6)
    return np.unique(arr)


def tune_threshold_on_oof(
    y_true: np.ndarray,
    prob: np.ndarray,
    *,
    metric: str,
    thresholds: np.ndarray,
) -> tuple[float, dict[str, float]]:
    """Select the threshold that maximizes the requested OOF metric."""
    if y_true.size == 0:
        return 0.5, {"tuned_metric": metric, "tuned_metric_value": 0.0}
    best_t = 0.5
    best_s = -1.0
    for t in thresholds:
        pred = (prob >= t).astype(np.int64)
        if metric == "acc":
            s = float(accuracy_score(y_true, pred))
        elif metric == "f1":
            s = float(f1_score(y_true, pred, zero_division=0))
        elif metric == "balanced_acc":
            s = float(balanced_accuracy_score(y_true, pred))
        else:
            raise ValueError(f"unknown metric: {metric}")
        if s > best_s + 1e-12:
            best_s = s
            best_t = float(t)
        elif abs(s - best_s) <= 1e-12 and abs(float(t) - 0.5) < abs(best_t - 0.5):
            best_t = float(t)

    pred_best = (prob >= best_t).astype(np.int64)
    return best_t, {
        "tuned_metric": metric,
        "tuned_metric_value": best_s,
        "oof_acc_at_t": float(accuracy_score(y_true, pred_best)),
        "oof_f1_at_t": float(f1_score(y_true, pred_best, zero_division=0)),
        "oof_balanced_acc_at_t": float(balanced_accuracy_score(y_true, pred_best)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="MVI 0/1: single-branch Serialized Patch Transformer on merged tumor and ring points")
    ap.add_argument("--manifest", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="mvi_spt_out")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_tumor", type=int, default=512, help="max sampled tumor points per patient")
    ap.add_argument("--max_ring", type=int, default=512, help="max sampled peritumor ring points per patient")
    ap.add_argument("--model_dim", type=int, default=128)
    ap.add_argument("--spt_ablation", type=str, default="full", choices=("full", "no_serialization", "no_transformer", "no_positional", "no_patch"))
    ap.add_argument("--loss", type=str, default="bce", choices=("bce", "focal"))
    ap.add_argument("--best_metric", type=str, default="auc", choices=("auc", "acc", "balanced_acc", "auc_acc", "auc_balanced_acc"))
    ap.add_argument("--focal_gamma", type=float, default=2.0)
    ap.add_argument(
        "--focal_alpha",
        type=float,
        default=-1.0,
        help="positive-class alpha for focal loss; <0 means auto neg/(pos+neg)",
    )
    ap.add_argument("--device", type=str, default="cuda", help="cuda or cpu")
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument(
        "--out_oof_csv",
        type=str,
        default=None,
        help="output out-of-fold probabilities CSV; default out_dir/mvi_spt_oof.csv",
    )
    ap.add_argument(
        "--oof_tune_metric",
        type=str,
        default="acc",
        choices=("acc", "f1", "balanced_acc", "none"),
        help="metric for OOF threshold tuning; none disables tuning",
    )
    ap.add_argument(
        "--oof_threshold_grid",
        type=str,
        default="",
        help="comma-separated thresholds; empty uses 0.05..0.95",
    )
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    rows = load_manifest(args.manifest)
    if len(rows) < 6:
        raise SystemExit(f"manifest has too few valid rows: {len(rows)} for {args.folds} folds")

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    if device.type == "cpu" and args.device.startswith("cuda"):
        print("[warn] CUDA unavailable; using CPU", file=sys.stderr)

    y = np.array([r.label for r in rows], dtype=np.int64)
    pos = max(1, int((y == 1).sum()))
    neg = max(1, int((y == 0).sum()))
    pos_weight = float(neg / pos)
    if args.focal_alpha < 0:
        args.focal_alpha = float(neg / (pos + neg))

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    fold_metrics: list[dict[str, float]] = []
    oof_y: dict[str, float] = {}
    oof_p: dict[str, float] = {}
    for fold_id, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(len(rows)), y)):
        tr_rows = [rows[i] for i in tr_idx]
        va_rows = [rows[i] for i in va_idx]
        print(f"=== fold {fold_id + 1}/{args.folds} | train={len(tr_rows)} val={len(va_rows)} ===", flush=True)
        m = run_fold(tr_rows, va_rows, args, device, pos_weight, fold_id)
        fold_metrics.append(m)
        print(f"fold {fold_id}: auc={m['auc']:.4f} acc={m['acc']:.4f} best_ep={int(m['best_epoch'])}", flush=True)
        # collect oof preds
        for k, v in m.items():
            if not k.startswith("oof/"):
                continue
            _, pid, kind = k.split("/", 2)
            if kind == "y":
                oof_y[pid] = float(v)
            else:
                oof_p[pid] = float(v)

    aucs = [m["auc"] for m in fold_metrics if not np.isnan(m["auc"])]
    accs = [m["acc"] for m in fold_metrics]
    summary_path = osp.join(args.out_dir, "cv_summary.txt")
    os.makedirs(args.out_dir, exist_ok=True)
    grid = (
        _parse_threshold_grid(args.oof_threshold_grid)
        if str(args.oof_threshold_grid).strip()
        else np.arange(0.05, 1.0, 0.01, dtype=np.float64)
    )

    y_oof_list: list[float] = []
    p_oof_list: list[float] = []
    for r in rows:
        if r.patient_id not in oof_y or r.patient_id not in oof_p:
            continue
        y_oof_list.append(oof_y[r.patient_id])
        p_oof_list.append(oof_p[r.patient_id])
    y_oof = np.asarray(y_oof_list, dtype=np.int64)
    p_oof = np.asarray(p_oof_list, dtype=np.float64)

    best_t = 0.5
    tune_info: dict[str, float] = {}
    if args.oof_tune_metric != "none" and y_oof.size > 0 and len(np.unique(y_oof)) >= 2:
        best_t, tune_info = tune_threshold_on_oof(y_oof, p_oof, metric=args.oof_tune_metric, thresholds=grid)
        print(
            f"[oof_tune] metric={args.oof_tune_metric} best_threshold={best_t:.4f} "
            f"value={tune_info.get('tuned_metric_value', 0):.4f} | "
            f"acc@t={tune_info.get('oof_acc_at_t', 0):.4f} f1@t={tune_info.get('oof_f1_at_t', 0):.4f} "
            f"bal_acc@t={tune_info.get('oof_balanced_acc_at_t', 0):.4f}",
            flush=True,
        )
    elif args.oof_tune_metric != "none":
        print("[oof_tune] skipped: OOF predictions are insufficient or contain one class", flush=True)

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"model=single_branch_spt spt_ablation={args.spt_ablation} folds={args.folds} epochs={args.epochs} max_tumor={args.max_tumor} max_ring={args.max_ring}\n")
        if aucs:
            f.write(f"mean_auc={float(np.mean(aucs)):.4f} std_auc={float(np.std(aucs)):.4f}\n")
        f.write(f"mean_acc={float(np.mean(accs)):.4f} std_acc={float(np.std(accs)):.4f}\n")
        if tune_info:
            f.write(f"oof_tune_metric={tune_info.get('tuned_metric', '')}\n")
            f.write(f"oof_best_threshold={best_t:.6f}\n")
            f.write(f"oof_tuned_metric_value={float(tune_info.get('tuned_metric_value', 0)):.6f}\n")
            f.write(f"oof_acc_at_best_threshold={float(tune_info.get('oof_acc_at_t', 0)):.6f}\n")
            f.write(f"oof_f1_at_best_threshold={float(tune_info.get('oof_f1_at_t', 0)):.6f}\n")
            f.write(
                f"oof_balanced_acc_at_best_threshold={float(tune_info.get('oof_balanced_acc_at_t', 0)):.6f}\n"
            )
    print(f"Wrote {summary_path}", flush=True)

    # Write OOF CSV (one row per patient). Useful for downstream thresholding / ROC.
    out_oof = args.out_oof_csv or osp.join(args.out_dir, "mvi_spt_oof.csv")
    os.makedirs(osp.dirname(out_oof) or ".", exist_ok=True)
    with open(out_oof, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "patient_id",
                "label",
                "prob",
                "pred",
                "pred_tuned",
                "oof_best_threshold",
                "oof_tune_metric",
            ],
        )
        w.writeheader()
        for r in rows:
            if r.patient_id not in oof_y or r.patient_id not in oof_p:
                continue
            yy, pp = oof_y[r.patient_id], oof_p[r.patient_id]
            w.writerow(
                {
                    "patient_id": r.patient_id,
                    "label": int(yy),
                    "prob": float(pp),
                    "pred": int(pp >= 0.5),
                    "pred_tuned": int(pp >= best_t) if tune_info else int(pp >= 0.5),
                    "oof_best_threshold": float(best_t) if tune_info else 0.5,
                    "oof_tune_metric": str(args.oof_tune_metric),
                }
            )
    print(f"wrote {out_oof} with OOF probabilities and tuned predictions", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


