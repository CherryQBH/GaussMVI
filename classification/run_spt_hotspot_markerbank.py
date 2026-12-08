"""Build train-fold hotspot clusters and prototype-memory scores for SPT models."""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
SPT_DIR = REPO_ROOT / 'classification'
PIPELINE = REPO_ROOT / 'mvi_pipeline'
sys.path.insert(0, str(SPT_DIR))
sys.path.insert(0, str(PIPELINE))

from train_mvi_serial_transformer_select2_loss_exp import (  # noqa: E402
    SingleBranchSPT,
    build_point_arrays,
    load_manifest,
)
from memory_bank import (  # noqa: E402
    kmeans_numpy,
    memory_scores,
    safe_ratio,
    select_marker_specs,
    stat_block,
)


def read_pickle(path: str) -> dict:
    with open(path, 'rb') as f:
        return pickle.load(f)


def region_indices(region: np.ndarray | None, n: int) -> dict[str, np.ndarray]:
    if region is None:
        return {
            'tumor': np.arange(n, dtype=np.int64),
            'ring': np.empty(0, dtype=np.int64),
        }
    return {
        'tumor': np.nonzero(region == 1)[0].astype(np.int64),
        'ring': np.nonzero(region == 2)[0].astype(np.int64),
    }


def eval_subsample(idx: np.ndarray, cap: int) -> np.ndarray:
    if idx.size <= cap:
        return idx
    step = max(1, idx.size // cap)
    return idx[::step][:cap]


def make_batch(point_feats: np.ndarray, device: torch.device) -> dict[str, torch.Tensor]:
    if point_feats.shape[0] == 0:
        x = np.zeros((1, point_feats.shape[1]), dtype=np.float32)
        mask = np.zeros((1, 1), dtype=bool)
    else:
        x = point_feats.astype(np.float32)
        mask = np.ones((1, x.shape[0]), dtype=bool)
    return {
        'point_feats': torch.from_numpy(x[None]).to(device),
        'point_mask': torch.from_numpy(mask).to(device),
    }


def spt_order(x: np.ndarray) -> np.ndarray:
    coord = x[:, 6:9] if x.shape[1] >= 9 else x[:, : min(3, x.shape[1])]
    if coord.shape[1] < 3:
        coord = np.pad(coord, ((0, 0), (0, 3 - coord.shape[1])))
    cmin = coord.min(axis=0, keepdims=True)
    cmax = coord.max(axis=0, keepdims=True)
    coord = (coord - cmin) / np.clip(cmax - cmin, 1e-6, None)
    score = coord[:, 0] + 1024.0 * coord[:, 1] + 1048576.0 * coord[:, 2]
    return np.argsort(score).astype(np.int64)


def patch_contributions(model: SingleBranchSPT, base_batch: dict[str, torch.Tensor], device: torch.device) -> tuple[float, np.ndarray]:
    with torch.no_grad():
        full_logit = float(model(base_batch).squeeze().detach().cpu())
    x = base_batch['point_feats']
    mask = base_batch['point_mask']
    n = int(mask.shape[1])
    if n == 0 or not bool(mask.any()):
        return full_logit, np.zeros(0, dtype=np.float32)
    num_tokens = int(model.encoder.num_tokens)
    order = spt_order(x[0].detach().cpu().numpy())
    token_locals = []
    for ti in range(num_tokens):
        a = (ti * n) // num_tokens
        z = ((ti + 1) * n) // num_tokens
        local = order[a:z]
        if local.size:
            token_locals.append(local)
    contrib = np.zeros(n, dtype=np.float32)
    chunk = 64
    for start in range(0, len(token_locals), chunk):
        toks = token_locals[start:start + chunk]
        bsz = len(toks)
        batch = {
            key: value.repeat((bsz, 1, 1)) if value.ndim == 3 else value.repeat((bsz, 1))
            for key, value in base_batch.items()
        }
        mask_batch = batch['point_mask'].clone()
        for bi, local in enumerate(toks):
            mask_batch[bi, torch.as_tensor(local, dtype=torch.long, device=device)] = False
        batch['point_mask'] = mask_batch
        with torch.no_grad():
            logits = model(batch).view(-1).detach().cpu().numpy()
        for local, occ_logit in zip(toks, logits):
            contribution = abs(full_logit - float(occ_logit))
            contrib[local] = np.maximum(contrib[local], contribution)
    if contrib.max() > 0:
        contrib = contrib / contrib.max()
    return full_logit, contrib.astype(np.float32)

def load_cloud(row, max_tumor: int, max_ring: int):
    feats, region = build_point_arrays(row.pickle_path)
    raw = read_pickle(row.pickle_path)
    n = feats.shape[0]
    regions = region_indices(region, n)
    tumor_global = eval_subsample(regions['tumor'], max_tumor)
    ring_global = eval_subsample(regions['ring'], max_ring)
    tumor_feats = feats[tumor_global]
    ring_feats = feats[ring_global]
    point_feats = np.concatenate([tumor_feats, ring_feats], axis=0)
    return feats, raw, tumor_global, ring_global, tumor_feats, ring_feats, point_feats


def cluster_rows_for_patient(row, model, device, seed, fold, split, args):
    feats, raw, tumor_global, ring_global, tumor_feats, ring_feats, point_feats = load_cloud(
        row, args.max_tumor, args.max_ring
    )
    batch = make_batch(point_feats, device)
    region_scores = None
    if args.hotspot_mode == 'model':
        _logit, point_scores = patch_contributions(model, batch, device)
        n_tumor = tumor_feats.shape[0]
        region_scores = {
            'tumor': point_scores[:n_tumor].astype(np.float32),
            'ring': point_scores[n_tumor:n_tumor + ring_feats.shape[0]].astype(np.float32),
        }
    with torch.no_grad():
        prob = float(torch.sigmoid(model(batch).squeeze()).detach().cpu())
    out = []
    regions = [('tumor', tumor_global, tumor_feats), ('ring', ring_global, ring_feats)]
    for region_name, region_global, region_feats in regions:
        if region_global.size == 0:
            continue
        if args.hotspot_mode == 'random':
            pid_seed = sum(ord(ch) for ch in str(row.patient_id))
            offset = 0 if region_name == 'tumor' else 1
            rng = np.random.default_rng(seed * 1000003 + fold * 9176 + pid_seed + offset)
            score = rng.random(region_global.size).astype(np.float32)
        else:
            score = region_scores[region_name] if region_scores is not None else np.zeros(0, dtype=np.float32)
            if score.size == 0:
                continue
        n_top = max(args.min_top_points, int(math.ceil(score.size * args.top_pct)))
        n_top = min(n_top, score.size)
        top_local = np.argsort(score)[-n_top:]
        top_global = region_global[top_local]
        xyz = np.asarray(raw.get('xyz'), dtype=np.float32)[top_global]
        if xyz.ndim != 2 or xyz.shape[0] == 0:
            continue
        k = max(1, min(args.max_clusters_per_region, xyz.shape[0] // max(1, args.min_cluster_points)))
        labels = kmeans_numpy(xyz, k=k, seed=seed * 1009 + fold * 101 + (0 if region_name == 'tumor' else 1))
        hu_un = np.asarray(raw['hu_un'], dtype=np.float64)
        hu_ap = np.asarray(raw['hu_ap'], dtype=np.float64)
        hu_vp = np.asarray(raw['hu_vp'], dtype=np.float64)
        hu_dp = np.asarray(raw['hu_dp'], dtype=np.float64)
        signed = np.asarray(raw.get('signed_dist_mm', np.zeros_like(hu_un)), dtype=np.float64)
        dist = np.asarray(raw.get('dist_to_tumor_mm', np.abs(signed)), dtype=np.float64)
        for cid in range(k):
            member_global = top_global[labels == cid]
            member_local = top_local[labels == cid]
            if member_global.size == 0:
                continue
            base = {
                'patient_id': row.patient_id,
                'label': int(row.label),
                'seed': int(seed),
                'fold': int(fold),
                'split': split,
                'region': region_name,
                'cluster_rank': int(cid),
                'n_top': int(n_top),
                'n_points': int(member_global.size),
                'region_points': int(region_global.size),
                'size_frac': float(member_global.size / max(1, region_global.size)),
                'score_sum': float(score[member_local].sum()),
                'score_mean': float(score[member_local].mean()),
                'score_max': float(score[member_local].max()),
                'spt_prob_full': prob,
                'center_x': float(np.mean(raw['xyz'][member_global, 0])),
                'center_y': float(np.mean(raw['xyz'][member_global, 1])),
                'center_z': float(np.mean(raw['xyz'][member_global, 2])),
                'signed_mean': float(np.mean(signed[member_global])),
                'dist_mean': float(np.mean(dist[member_global])),
            }
            g = member_global
            features = {
                'eer_delta_ap_un': hu_ap[g] - hu_un[g],
                'eer_ratio_ap_un': safe_ratio(hu_ap[g], hu_un[g]),
                'ler_delta_vp_ap': hu_vp[g] - hu_ap[g],
                'ler_ratio_vp_ap': safe_ratio(hu_vp[g], hu_ap[g]),
                'ler_delta_dp_un': hu_dp[g] - hu_un[g],
                'ler_ratio_dp_un': safe_ratio(hu_dp[g], hu_un[g]),
                'hu_un': hu_un[g],
                'hu_ap': hu_ap[g],
                'hu_vp': hu_vp[g],
                'hu_dp': hu_dp[g],
                'signed_dist': signed[g],
                'dist_to_tumor': dist[g],
            }
            for name, values in features.items():
                base.update(stat_block(name, values))
            out.append(base)
    return out


def eval_binary(y: np.ndarray, score: np.ndarray, name: str) -> dict[str, float | str]:
    ok = np.isfinite(score)
    y = y[ok].astype(int)
    score = score[ok].astype(float)
    auc = float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else math.nan
    best = {'method': name, 'auc': auc, 'threshold': 0.5, 'acc': math.nan, 'balanced_acc': math.nan, 'f1': math.nan}
    if score.size == 0:
        return best
    p = int((y == 1).sum())
    n = int((y == 0).sum())
    lo, hi = float(np.min(score)), float(np.max(score))
    grid = np.array([lo]) if lo == hi else np.linspace(lo, hi, 1001)
    for t in grid:
        pred = score >= t
        tp = int((pred & (y == 1)).sum())
        tn = int(((~pred) & (y == 0)).sum())
        fp = n - tn
        fn = p - tp
        acc = float((tp + tn) / max(1, p + n))
        bal = float(0.5 * (tp / max(1, p) + tn / max(1, n)))
        f1 = float(0.0 if (2 * tp + fp + fn) == 0 else (2 * tp) / (2 * tp + fp + fn))
        cand = {'method': name, 'auc': auc, 'threshold': float(t), 'acc': acc, 'balanced_acc': bal, 'f1': f1}
        if (cand['acc'], cand['auc'], cand['balanced_acc'], cand['f1']) > (best['acc'] if np.isfinite(best['acc']) else -1, best['auc'] if np.isfinite(best['auc']) else -1, best['balanced_acc'] if np.isfinite(best['balanced_acc']) else -1, best['f1'] if np.isfinite(best['f1']) else -1):
            best = cand
    return best

def normalize01(x: np.ndarray) -> np.ndarray:
    x = x.astype(float)
    mn = np.nanmin(x)
    mx = np.nanmax(x)
    if not np.isfinite(mn) or not np.isfinite(mx) or mx <= mn:
        return np.full_like(x, 0.5, dtype=float)
    return (x - mn) / (mx - mn)


def build(args):
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_manifest(str(args.manifest))
    y_all = np.array([r.label for r in rows], dtype=int)
    spt_oof = pd.read_csv(args.spt_oof)
    prob_col = 'prob' if 'prob' in spt_oof.columns else 'prob_oof'
    spt_oof = spt_oof[['patient_id', 'label', prob_col]].rename(columns={prob_col: 'prob_spt'})
    device = torch.device(args.device if args.device.startswith('cuda') and torch.cuda.is_available() else 'cpu')
    all_clusters = []
    all_markers = []
    all_memory = []
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(len(rows)), y_all)):
        ckpt_path = args.spt_ckpt_dir / f'mvi_spt_fold{fold}.pt'
        print(f'[fold] {fold} ckpt={ckpt_path}', flush=True)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = SingleBranchSPT(
            in_dim=int(ckpt['in_dim']),
            model_dim=int(ckpt['model_dim']),
            spt_ablation=ckpt.get('spt_ablation', 'full'),
        ).to(device)
        model.load_state_dict(ckpt['model'])
        model.eval()
        fold_clusters = []
        for split, indices in [('train', tr_idx), ('val', va_idx)]:
            for i in indices:
                fold_clusters.extend(cluster_rows_for_patient(rows[i], model, device, args.seed, fold, split, args))
        cdf = pd.DataFrame(fold_clusters)
        all_clusters.append(cdf)
        train_c = cdf[cdf['split'] == 'train'].copy()
        val_c = cdf[cdf['split'] == 'val'].copy()
        markers = select_marker_specs(train_c, max_markers=args.max_markers, min_auc=args.min_marker_auc)
        markers.insert(0, 'fold', fold)
        markers.insert(0, 'seed', args.seed)
        all_markers.append(markers)
        mem = memory_scores(train_c, val_c, markers)
        mem.insert(0, 'fold', fold)
        mem.insert(0, 'seed', args.seed)
        all_memory.append(mem)
    clusters = pd.concat(all_clusters, ignore_index=True)
    markers = pd.concat(all_markers, ignore_index=True)
    memory = pd.concat(all_memory, ignore_index=True)
    memory = memory.groupby(['patient_id', 'label'], as_index=False).agg(
        memory_pos=('memory_pos', 'mean'),
        memory_neg=('memory_neg', 'mean'),
        memory_proto_pos=('memory_proto_pos', 'mean'),
        memory_proto_neg=('memory_proto_neg', 'mean'),
        memory_bank_margin=('memory_bank_margin', 'mean'),
        memory_proto_margin=('memory_proto_margin', 'mean'),
        memory_margin=('memory_margin', 'mean'),
        n_marker_features=('n_marker_features', 'mean'),
        n_pos_bank=('n_pos_bank', 'mean'),
        n_neg_bank=('n_neg_bank', 'mean'),
    )
    memory = memory.merge(spt_oof, on=['patient_id', 'label'], how='left')
    clusters.to_csv(args.out_dir / 'spt_hotspot_cluster_biomarkers.csv', index=False)
    markers.to_csv(args.out_dir / 'selected_spt_eer_ler_marker_features_by_fold.csv', index=False)
    memory.to_csv(args.out_dir / 'spt_marker_memory_oof.csv', index=False)
    y = memory['label'].to_numpy(dtype=int)
    spt = memory['prob_spt'].to_numpy(dtype=float)
    mem_margin = memory['memory_margin'].to_numpy(dtype=float)
    mem_norm = normalize01(mem_margin)
    out = [eval_binary(y, spt, 'SingleBranchSPT')]
    out.append(eval_binary(y, mem_margin, 'SPT_hotspot_EER_LER_memory_margin'))
    out.append(eval_binary(y, mem_norm, 'SPT_hotspot_EER_LER_memory_norm'))
    best_blend = None
    for alpha in np.linspace(0.0, args.max_alpha, args.alpha_steps):
        blend = (1.0 - alpha) * spt + alpha * mem_norm
        r = eval_binary(y, blend, f'SPT_plus_hotspot_memory_alpha_{alpha:.3f}')
        r['alpha_marker'] = float(alpha)
        out.append(r)
        if best_blend is None or (r['acc'], r['auc'], r['balanced_acc'], r['f1']) > (best_blend['acc'], best_blend['auc'], best_blend['balanced_acc'], best_blend['f1']):
            best_blend = r
    summary = pd.DataFrame(out).sort_values(['acc', 'auc', 'balanced_acc', 'f1'], ascending=False)
    summary.to_csv(args.out_dir / 'summary_metrics.csv', index=False)
    meta = vars(args).copy()
    meta.update({
        'n_patients': len(rows),
        'label_counts': dict(pd.Series([r.label for r in rows]).value_counts().sort_index()),
        'note': 'Single-branch SPT patch-occlusion/random hotspots -> regional EER/LER/HU clusters -> train-fold memory-bank similarity -> SPT ensemble.',
    })
    with open(args.out_dir / 'run_meta.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, default=str)
    print(summary.head(20).to_string(index=False), flush=True)
    print(f'[done] {args.out_dir}', flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--spt_ckpt_dir', type=Path, required=True)
    ap.add_argument('--spt_oof', type=Path, required=True)
    ap.add_argument('--out_dir', type=Path, required=True)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max_tumor', type=int, default=2500)
    ap.add_argument('--max_ring', type=int, default=2500)
    ap.add_argument('--top_pct', type=float, default=0.08)
    ap.add_argument('--hotspot_mode', choices=('model', 'random'), default='model')
    ap.add_argument('--max_clusters_per_region', type=int, default=6)
    ap.add_argument('--min_top_points', type=int, default=8)
    ap.add_argument('--min_cluster_points', type=int, default=3)
    ap.add_argument('--max_markers', type=int, default=40)
    ap.add_argument('--min_marker_auc', type=float, default=0.60)
    ap.add_argument('--max_alpha', type=float, default=0.50)
    ap.add_argument('--alpha_steps', type=int, default=101)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    build(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

