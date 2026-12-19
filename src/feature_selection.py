"""
Phase 1 (Section 2.3) Strictly Causal 4-Stage Training-Set Feature Funnel:
  Stage 1: Cross-Era Stationarity Screen (rejects calendar/decade drift features)
  Stage 2: Monotonic & Nonlinear U-Shaped Tail Relevance on Purged Forward Realized Sharpe Target
  Stage 3: Drawer-Aware Spearman Collinearity Pruning (|corr| > 0.75, slimming 53 Vibe features
           to ~16 core representatives while preserving orthogonal shock/divergence macro signals)
  Stage 4: Purged Expanding Inner-CV Module Ablation

STRICT ZERO LOOK-AHEAD:
All statistics are computed ONLY on valid training rows t where t + horizon <= cutoff_idx!
"""
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def _spearman_corr_matrix(X: np.ndarray) -> np.ndarray:
    ranks = pd.DataFrame(X).rank(axis=0, method="average").values
    ranks_centered = ranks - np.nanmean(ranks, axis=0, keepdims=True)
    norms = np.sqrt(np.nansum(ranks_centered ** 2, axis=0, keepdims=True))
    norms = np.where(norms < 1e-12, 1.0, norms)
    normed = np.nan_to_num(ranks_centered / norms, nan=0.0)
    return normed.T @ normed


def _rank_corr_1d(x_rank: np.ndarray, y_rank: np.ndarray) -> float:
    xc = x_rank - np.mean(x_rank)
    yc = y_rank - np.mean(y_rank)
    denom = np.sqrt(np.sum(xc ** 2) * np.sum(yc ** 2))
    if denom < 1e-12:
        return 0.0
    return float(np.sum(xc * yc) / denom)


def run_causal_feature_funnel(
    X_train: np.ndarray,
    feature_names: List[str],
    feature_groups: Dict[str, List[str]],
    sharpe_target: np.ndarray,
    vol_target: np.ndarray,
    corr_threshold: float = 0.75,
    max_vibe_features: int = 16,
) -> Tuple[List[str], pd.DataFrame]:
    """
    Execute Stages 1-3 strictly inside historical purged training data.
    Evaluates features primarily on their ability to differentiate forward risk-adjusted
    Sharpe ratio (both monotonically and in nonlinear 20%/80% tails!).
    """
    n_samples, _ = X_train.shape
    half = n_samples // 2

    col_to_group = {}
    for gname, cols in feature_groups.items():
        for c in cols:
            col_to_group[c] = gname

    sh_rank_all = pd.Series(sharpe_target).rank().values
    sh_rank_h1 = pd.Series(sharpe_target[:half]).rank().values
    sh_rank_h2 = pd.Series(sharpe_target[half:]).rank().values
    vol_rank_all = pd.Series(vol_target).rank().values

    sh_sd = max(float(np.std(sharpe_target)), 1e-6)

    records = []
    stage2_survivors = []

    for j, fname in enumerate(feature_names):
        x = X_train[:, j]
        gname = col_to_group.get(fname, "other")

        sd_all = float(np.std(x))
        if sd_all < 1e-8 or np.isnan(sd_all):
            records.append(
                {
                    "feature": fname,
                    "group": gname,
                    "mean_shift": 99.0,
                    "std_ratio": 99.0,
                    "ic_sharpe": 0.0,
                    "nl_tail_sharpe": 0.0,
                    "relevance_score": 0.0,
                    "status": "dropped_constant",
                }
            )
            continue

        # --- Stage 1: Cross-Era Stationarity Screen ---
        x1, x2 = x[:half], x[half:]
        mean_shift = abs(float(np.mean(x2) - np.mean(x1))) / sd_all
        sd1, sd2 = max(float(np.std(x1)), 1e-8), max(float(np.std(x2)), 1e-8)
        std_ratio = max(sd1, sd2) / min(sd1, sd2)

        if mean_shift > 1.35 or std_ratio > 3.60:
            records.append(
                {
                    "feature": fname,
                    "group": gname,
                    "mean_shift": round(mean_shift, 3),
                    "std_ratio": round(std_ratio, 3),
                    "ic_sharpe": 0.0,
                    "nl_tail_sharpe": 0.0,
                    "relevance_score": 0.0,
                    "status": "dropped_nonstationary",
                }
            )
            continue

        # --- Stage 2: Monotonic & Nonlinear Tail Discrimination on Forward Realized Sharpe ---
        xr_all = pd.Series(x).rank().values
        xr_h1 = pd.Series(x1).rank().values
        xr_h2 = pd.Series(x2).rank().values

        ic_sh = _rank_corr_1d(xr_all, sh_rank_all)
        ic_sh_1, ic_sh_2 = _rank_corr_1d(xr_h1, sh_rank_h1), _rank_corr_1d(xr_h2, sh_rank_h2)
        ic_vol = _rank_corr_1d(xr_all, vol_rank_all)

        cons_mult = 1.25 if (ic_sh_1 * ic_sh_2 > 0) else 0.80

        q20, q80 = np.percentile(x, [20, 80])
        bot_m = x <= q20
        top_m = x >= q80
        mid_m = (~bot_m) & (~top_m)
        if np.sum(bot_m) > 20 and np.sum(top_m) > 20 and np.sum(mid_m) > 40:
            nl_sh = max(
                abs(float(np.mean(sharpe_target[top_m]) - np.mean(sharpe_target[mid_m]))),
                abs(float(np.mean(sharpe_target[bot_m]) - np.mean(sharpe_target[mid_m]))),
                abs(float(np.mean(sharpe_target[top_m]) - np.mean(sharpe_target[bot_m]))) * 0.75,
            ) / sh_sd
        else:
            nl_sh = 0.0

        # Prioritize forward risk-adjusted Sharpe signal (85%) + tail risk awareness (15%)
        rel_score = 0.85 * (abs(ic_sh) * cons_mult + 0.35 * nl_sh) + 0.15 * abs(ic_vol)

        if rel_score < 0.022:
            status = "dropped_low_signal"
        else:
            status = "candidate_stage3"
            stage2_survivors.append((j, fname, gname, rel_score))

        records.append(
            {
                "feature": fname,
                "group": gname,
                "mean_shift": round(mean_shift, 3),
                "std_ratio": round(std_ratio, 3),
                "ic_sharpe": round(ic_sh, 4),
                "nl_tail_sharpe": round(nl_sh, 4),
                "relevance_score": round(rel_score, 4),
                "status": status,
            }
        )

    # --- Stage 3: Collinearity Pruning (|Spearman corr| > threshold) + Vibe Cap ---
    stage2_survivors.sort(key=lambda item: item[3], reverse=True)
    surv_indices = [item[0] for item in stage2_survivors]

    selected_names: List[str] = []
    selected_pos_in_surv: List[int] = []
    vibe_count = 0

    if len(surv_indices) > 0:
        corr_mat = np.abs(_spearman_corr_matrix(X_train[:, surv_indices]))
        status_lookup = {}
        for pos_idx, (_, fname, gname, _) in enumerate(stage2_survivors):
            if gname == "vibe" and vibe_count >= max_vibe_features:
                status_lookup[fname] = "pruned_vibe_cap"
                continue
            # Use 0.75 collinearity cap inside K-line vibe, 0.82 for distinct cross-market shocks vs levels
            eff_thresh = corr_threshold if gname == "vibe" else max(corr_threshold, 0.82)
            is_collinear = False
            for kept_pos in selected_pos_in_surv:
                if corr_mat[pos_idx, kept_pos] > eff_thresh:
                    is_collinear = True
                    break
            if is_collinear:
                status_lookup[fname] = "pruned_collinear"
            else:
                selected_pos_in_surv.append(pos_idx)
                selected_names.append(fname)
                if gname == "vibe":
                    vibe_count += 1
                status_lookup[fname] = "SELECTED"

        for rec in records:
            if rec["feature"] in status_lookup:
                rec["status"] = status_lookup[rec["feature"]]

    audit_df = pd.DataFrame(records).sort_values("relevance_score", ascending=False).reset_index(drop=True)
    return selected_names, audit_df
