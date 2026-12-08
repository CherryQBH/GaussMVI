"""Select train-fold markers and compute prototype-memory scores."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


MARKER_COLUMNS = [
    'feature', 'stat', 'agg', 'train_auc_oriented', 'sign_pos_high',
    'effect_size', 'coverage', 'stable_frac', 'marker_score',
]
MEMORY_COLUMNS = [
    'patient_id', 'label', 'memory_pos', 'memory_neg', 'memory_proto_pos',
    'memory_proto_neg', 'memory_bank_margin', 'memory_proto_margin',
    'memory_margin', 'n_marker_features', 'n_pos_bank', 'n_neg_bank',
]


def kmeans_numpy(x: np.ndarray, k: int, seed: int, steps: int = 25) -> np.ndarray:
    n = x.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    k = max(1, min(k, n))
    rng = np.random.default_rng(seed)
    centers = x[rng.choice(n, size=k, replace=False)].copy()
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(steps):
        d = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new_labels = d.argmin(axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(k):
            m = labels == j
            if m.any():
                centers[j] = x[m].mean(axis=0)
    return labels


def safe_ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    den = np.where(np.abs(b) < 1e-3, np.sign(b) * 1e-3 + (b == 0) * 1e-3, b)
    return a / den


def stat_block(prefix: str, values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {f"{prefix}_{k}": math.nan for k in ("n", "mean", "std", "q10", "q25", "q50", "q75", "q90", "min", "max")}
    return {
        f"{prefix}_n": float(values.size),
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_std": float(np.std(values)),
        f"{prefix}_q10": float(np.quantile(values, 0.10)),
        f"{prefix}_q25": float(np.quantile(values, 0.25)),
        f"{prefix}_q50": float(np.quantile(values, 0.50)),
        f"{prefix}_q75": float(np.quantile(values, 0.75)),
        f"{prefix}_q90": float(np.quantile(values, 0.90)),
        f"{prefix}_min": float(np.min(values)),
        f"{prefix}_max": float(np.max(values)),
    }


def patient_feature_table(clusters: pd.DataFrame, specs: list[tuple[str, str, str]]) -> pd.DataFrame:
    rows = []
    for pid, g in clusters.groupby("patient_id", sort=False):
        row = {"patient_id": pid, "label": int(g["label"].iloc[0])}
        for feature, stat, agg in specs:
            col = f"{feature}_{stat}"
            vals = pd.to_numeric(g[col], errors="coerce").to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            key = f"{feature}_{stat}__{agg}"
            if vals.size == 0:
                row[key] = np.nan
            elif agg == "mean":
                row[key] = float(vals.mean())
            elif agg == "max":
                row[key] = float(vals.max())
            elif agg == "min":
                row[key] = float(vals.min())
            else:
                raise ValueError(agg)
        rows.append(row)
    return pd.DataFrame(rows)


def auc_oriented(y: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    mask = np.isfinite(x)
    y = y[mask]
    x = x[mask]
    if x.size < 4 or len(np.unique(y)) < 2:
        return math.nan, 1.0
    auc = float(roc_auc_score(y, x))
    if auc < 0.5:
        return 1.0 - auc, -1.0
    return auc, 1.0


def select_marker_specs(train_clusters: pd.DataFrame, max_markers: int, min_auc: float) -> pd.DataFrame:
    if train_clusters.empty or not {'patient_id', 'label'}.issubset(train_clusters.columns):
        return pd.DataFrame(columns=MARKER_COLUMNS)
    base_features = ['eer_delta_ap_un', 'eer_ratio_ap_un', 'ler_delta_vp_ap', 'ler_ratio_vp_ap', 'ler_delta_dp_un', 'ler_ratio_dp_un']
    stats = ['mean', 'std', 'q10', 'q25', 'q50', 'q75', 'q90', 'min', 'max']
    aggs = ['mean', 'max', 'min']
    specs = [(f, s, a) for f in base_features for s in stats for a in aggs]
    pt = patient_feature_table(train_clusters, specs)
    y = pt['label'].to_numpy(dtype=int)
    rows = []
    for f, s, a in specs:
        key = f'{f}_{s}__{a}'
        x = pd.to_numeric(pt[key], errors='coerce').to_numpy(dtype=float)
        auc, sign = auc_oriented(y, x)
        if not np.isfinite(auc) or auc < min_auc:
            continue
        finite = np.isfinite(x)
        coverage = float(finite.mean())
        oriented = x * sign
        pos = oriented[(y == 1) & finite]
        neg = oriented[(y == 0) & finite]
        pooled = float(np.nanstd(oriented[finite]) + 1e-6)
        effect = float((np.nanmean(pos) - np.nanmean(neg)) / pooled) if len(pos) and len(neg) else 0.0
        stable_hits = 0
        stable_total = 0
        if min(int((y == 0).sum()), int((y == 1).sum())) >= 3:
            skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=13)
            for sub_idx, _ in skf.split(np.zeros(len(y)), y):
                sub_auc, sub_sign = auc_oriented(y[sub_idx], x[sub_idx])
                if np.isfinite(sub_auc):
                    stable_total += 1
                    if sub_auc >= 0.55 and sub_sign == sign:
                        stable_hits += 1
        stable_frac = float(stable_hits / stable_total) if stable_total else 1.0
        marker_score = float((auc - 0.5) * max(effect, 0.0) * stable_frac * math.sqrt(max(coverage, 1e-6)))
        if stable_frac < 0.67 or effect <= 0:
            continue
        rows.append({
            'feature': f,
            'stat': s,
            'agg': a,
            'train_auc_oriented': auc,
            'sign_pos_high': sign,
            'effect_size': effect,
            'coverage': coverage,
            'stable_frac': stable_frac,
            'marker_score': marker_score,
        })
    out = pd.DataFrame(rows, columns=MARKER_COLUMNS)
    if out.empty:
        return out
    return out.sort_values(['marker_score', 'train_auc_oriented', 'feature', 'stat', 'agg'], ascending=[False, False, True, True, True]).head(max_markers).reset_index(drop=True)


def memory_scores(train_clusters: pd.DataFrame, val_clusters: pd.DataFrame, marker_df: pd.DataFrame) -> pd.DataFrame:
    if {'patient_id', 'label'}.issubset(val_clusters.columns):
        val_ids = val_clusters[['patient_id', 'label']].drop_duplicates().copy()
    else:
        val_ids = pd.DataFrame(columns=['patient_id', 'label'])
    if marker_df.empty or train_clusters.empty or val_clusters.empty:
        empty = val_ids.assign(
            memory_pos=np.nan,
            memory_neg=np.nan,
            memory_proto_pos=np.nan,
            memory_proto_neg=np.nan,
            memory_bank_margin=np.nan,
            memory_proto_margin=np.nan,
            memory_margin=np.nan,
            n_marker_features=0,
            n_pos_bank=0,
            n_neg_bank=0,
        )
        return empty[MEMORY_COLUMNS]
    specs = [(r.feature, r.stat, r.agg) for r in marker_df.itertuples(index=False)]
    train_pt = patient_feature_table(train_clusters, specs)
    val_pt = patient_feature_table(val_clusters, specs)
    keys = [f'{f}_{s}__{a}' for f, s, a in specs]
    train_x = train_pt[keys].to_numpy(dtype=float)
    val_x = val_pt[keys].to_numpy(dtype=float)
    med = np.nanmedian(train_x, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    train_x = np.where(np.isfinite(train_x), train_x, med)
    val_x = np.where(np.isfinite(val_x), val_x, med)
    sign = marker_df['sign_pos_high'].to_numpy(dtype=float)
    train_x = train_x * sign
    val_x = val_x * sign
    center = np.nanmedian(train_x, axis=0)
    scale = np.nanquantile(train_x, 0.75, axis=0) - np.nanquantile(train_x, 0.25, axis=0)
    fallback = np.nanstd(train_x, axis=0) + 1e-6
    scale = np.where(scale < 1e-6, fallback, scale)
    scale = np.where(scale < 1e-6, 1.0, scale)
    train_z = (train_x - center) / scale
    val_z = (val_x - center) / scale
    ytr = train_pt['label'].to_numpy(dtype=int)
    pos_bank = train_z[ytr == 1]
    neg_bank = train_z[ytr == 0]
    pos_proto = pos_bank.mean(axis=0) if len(pos_bank) else np.zeros(train_z.shape[1], dtype=float)
    neg_proto = neg_bank.mean(axis=0) if len(neg_bank) else np.zeros(train_z.shape[1], dtype=float)
    tau = math.sqrt(max(1, train_z.shape[1]))
    rows = []
    for i, r in enumerate(val_pt.itertuples(index=False)):
        z = val_z[i]
        def topk_rbf(bank: np.ndarray) -> float:
            if not len(bank):
                return math.nan
            dist = np.linalg.norm(bank - z[None, :], axis=1)
            sim = np.exp(-dist / max(tau, 1e-6))
            return float(np.mean(np.sort(sim)[-min(5, len(sim)):]))
        pos_sim = topk_rbf(pos_bank)
        neg_sim = topk_rbf(neg_bank)
        pos_proto_sim = float(math.exp(-np.linalg.norm(z - pos_proto) / max(tau, 1e-6)))
        neg_proto_sim = float(math.exp(-np.linalg.norm(z - neg_proto) / max(tau, 1e-6)))
        bank_margin = pos_sim - neg_sim
        proto_margin = pos_proto_sim - neg_proto_sim
        rows.append({
            'patient_id': r.patient_id,
            'label': int(r.label),
            'memory_pos': pos_sim,
            'memory_neg': neg_sim,
            'memory_proto_pos': pos_proto_sim,
            'memory_proto_neg': neg_proto_sim,
            'memory_bank_margin': bank_margin,
            'memory_proto_margin': proto_margin,
            'memory_margin': 0.5 * bank_margin + 0.5 * proto_margin,
            'n_marker_features': len(keys),
            'n_pos_bank': int(len(pos_bank)),
            'n_neg_bank': int(len(neg_bank)),
        })
    return pd.DataFrame(rows, columns=MEMORY_COLUMNS)
