"""
Part 2 Step 2 (60 -> 80 pts): Pure-Math 3D Joint Convex Portfolio Optimization (Model 2)
(`src/multi_asset_3d_opt.py`) — ZERO Machine Learning, ZERO Look-Ahead Bias.

Exact scale-aligned 3D MVO + L1 friction problem (embeds 2D Vol-Parity at rho = 1.0):
  min_{w in C_t}  (lam / 2) * w^T Sigma_tilde(rho_t) w - w^T mu_tilde_t
                  + kappa * cost_rate * ||w - w_{t-1}||_1
where:
  mu_tilde_t = lam * (target_vol / sqrt(N)) * (sigma_t * theta_t * s_t)
  Sigma_tilde_t(rho_t) = (1 - rho_t) * Sigma_t + rho_t * Target(Sigma_t)

Supports:
  - Fixed prior shrinkage rho in [0.0, 1.0]
  - Zero-parameter dynamic Ledoit-Wolf shrinkage on non-overlapping 5-day blocks (offsets 0..4 averaged)
  - Sign-consistency box bounds (w_i * sign(s_i) >= 0) eliminating counter-trend ghost hedges
  - Optional causal trend-SNR tilt theta_{i,t} computed strictly from frozen zero-param A5 returns
  - Optional soft commodity L1 gross cap via exact 3-block consensus ADMM
  - Optional capped ex-ante vol-matching scalar g_t in [0.85, 1.25] (Scenario A contingency)
  - Mandatory unshrunk covariance downscale-only crisis vol brake (<= target_vol)
"""
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from multi_asset_engine import ASSET_CLASS, GOLDEN10_ASSETS


def _compound_overlap_returns(ex_vals: np.ndarray, block: int = 5) -> np.ndarray:
    """Strictly causal overlapping `block`-day compounded excess returns."""
    T, N = ex_vals.shape
    r_comp = np.full((T, N), np.nan, dtype=float)
    if block <= 1:
        r_comp[:] = ex_vals
        return r_comp
    log_gross = np.log1p(np.clip(ex_vals, -0.99, 10.0))
    csum = np.vstack([np.zeros((1, N)), np.cumsum(log_gross, axis=0)])
    r_comp[block - 1 :] = np.expm1(csum[block:] - csum[: T - block + 1])
    return r_comp


def compute_ledoit_wolf_diag_shrinkage_series(
    excess_ret_df: pd.DataFrame,
    assets: List[str] = GOLDEN10_ASSETS,
    window: int = 252,
    block: int = 5,
    ema_span: int = 20,
    clip_bounds: Tuple[float, float] = (0.15, 0.90),
    target_mode: str = "diag",
) -> pd.Series:
    """
    Strictly causal zero-parameter Ledoit-Wolf analytical shrinkage intensity rho_t
    computed on non-overlapping `block`-day compounded excess returns (timezone-safe!).
    Averages across all `offset in 0..block-1` grids to avoid start-day sawtooth jitter,
    fills pre-warmup with midpoint 0.50, and applies causal EMA smoothing.
    """
    assert target_mode in ("diag", "const_corr")
    ex_vals = excess_ret_df[assets].values.astype(float)
    T, N = ex_vals.shape
    r_comp = _compound_overlap_returns(ex_vals, block=block)
    M = window // block
    min_start = window + block - 1

    rho_raw = np.full(T, 0.50, dtype=float)
    eye_n = np.eye(N, dtype=float)
    off_mask = ~np.eye(N, dtype=bool)
    lo_b, hi_b = float(clip_bounds[0]), float(clip_bounds[1])

    for t in range(min_start, T):
        offset_vals = []
        for off in range(block):
            end_i = t - off
            idx = end_i - np.arange(M, dtype=int) * block
            if idx[-1] < block - 1:
                continue
            X = r_comp[idx]
            if not np.all(np.isfinite(X)):
                continue
            mu = np.mean(X, axis=0, keepdims=True)
            sd = np.std(X, axis=0, ddof=0, keepdims=True)
            sd = np.maximum(sd, 1e-8)
            Z = (X - mu) / sd
            S = (Z.T @ Z) / float(M)

            if target_mode == "diag":
                target = eye_n
            else:
                r_bar = float(np.clip(np.mean(S[off_mask]), -0.20, 0.80)) if N > 1 else 0.0
                target = np.full((N, N), r_bar, dtype=float)
                np.fill_diagonal(target, 1.0)

            # Ledoit-Wolf exact finite-sample estimator on standardized blocks
            # pi_hat = (1/M) * sum_k ||z_k z_k^T - S||_F^2
            outer_diff = (Z[:, :, None] * Z[:, None, :]) - S[None, :, :]
            pi_hat = float(np.mean(np.sum(outer_diff * outer_diff, axis=(1, 2))))
            gamma_hat = float(np.sum((S - target) * (S - target)))
            rho_o = (pi_hat / float(M)) / max(gamma_hat, 1e-8)
            offset_vals.append(float(np.clip(rho_o, lo_b, hi_b)))

        if offset_vals:
            rho_raw[t] = float(np.mean(offset_vals))

    s_out = pd.Series(rho_raw, index=excess_ret_df.index, name=f"lw_rho_{target_mode}_w{window}")
    if ema_span > 1:
        s_out = s_out.ewm(span=ema_span, adjust=False).mean()
    return s_out.clip(lower=lo_b, upper=hi_b)


def shrink_cov_matrix(cov_t: np.ndarray, rho_t: float, target_mode: str = "diag") -> np.ndarray:
    """
    Convex combination of strictly PD `cov_t` and strictly PD target covariance:
      - 'diag'       : Target = diag(cov_t)
      - 'const_corr' : Target = D_t @ [(1 - r_bar)*I + r_bar*11^T] @ D_t
    Always symmetric strictly positive definite for rho_t in [0, 1].
    """
    r = float(np.clip(rho_t, 0.0, 1.0))
    if r <= 0.0:
        return 0.5 * (cov_t + cov_t.T)
    diag_v = np.maximum(np.diag(cov_t), 1e-12)
    if target_mode == "diag":
        target = np.diag(diag_v)
    elif target_mode == "const_corr":
        n = cov_t.shape[0]
        sd = np.sqrt(diag_v)
        corr = cov_t / np.outer(sd, sd)
        off_mask = ~np.eye(n, dtype=bool)
        r_bar = float(np.clip(np.mean(corr[off_mask]), -0.20, 0.80)) if n > 1 else 0.0
        t_corr = np.full((n, n), r_bar, dtype=float)
        np.fill_diagonal(t_corr, 1.0)
        target = np.outer(sd, sd) * t_corr
    else:
        raise ValueError(f"Unknown target_mode: {target_mode}")
    out = (1.0 - r) * cov_t + r * target
    return 0.5 * (out + out.T)


def compute_causal_snr_tilt_df(
    excess_ret_df: pd.DataFrame,
    a5_signals_df: pd.DataFrame,
    assets: List[str] = GOLDEN10_ASSETS,
    window: int = 1260,
    min_periods: int = 504,
    cost_rate: float = 0.0003,
    ema_span: int = 20,
    downside_only: bool = False,
) -> pd.DataFrame:
    """
    Zero-leakage, zero-ML-in-sample-bias causal trendability tilt theta_{i,t}.
    Computed strictly from frozen zero-parameter A5_Core_MultiStyle standalone
    excess returns across 1996-10-31..end_date, smoothed with EMA20 and shifted by 1 day.
    """
    out = {}
    for a in assets:
        s = a5_signals_df[a].astype(float).fillna(0.0)
        s_prev = s.shift(1).fillna(0.0)
        ds = (s - s_prev).abs()
        r_a5 = s_prev * excess_ret_df[a].astype(float).fillna(0.0) - cost_rate * ds

        mu = r_a5.rolling(window, min_periods=min_periods).mean()
        sd = r_a5.rolling(window, min_periods=min_periods).std().clip(lower=1e-6)
        sr_ann = (mu / sd) * np.sqrt(252.0)

        if downside_only:
            diff = np.minimum(0.0, sr_ann - 0.15)
            theta_raw = (1.0 + 0.35 * np.tanh(diff / 0.50)).clip(lower=0.75, upper=1.05)
        else:
            theta_raw = (1.0 + 0.35 * np.tanh((sr_ann - 0.25) / 0.50)).clip(lower=0.75, upper=1.25)

        theta_s = theta_raw.fillna(1.0).ewm(span=ema_span, adjust=False).mean().shift(1).fillna(1.0)
        out[a] = theta_s.values
    return pd.DataFrame(out, index=excess_ret_df.index, columns=assets)


def _project_signed_l1_box(
    v: np.ndarray, lo: np.ndarray, hi: np.ndarray, l1_cap: float
) -> np.ndarray:
    """
    Exact Euclidean projection onto {z : lo_i <= z_i <= hi_i, sum_i |z_i| <= l1_cap}
    assuming 0 in [lo_i, hi_i] for every coordinate i.
    KKT condition: z_i(tau) = clip(sign(v_i) * max(|v_i| - tau, 0), lo_i, hi_i).
    """
    z0 = np.clip(v, lo, hi)
    if float(np.sum(np.abs(z0))) <= l1_cap:
        return z0
    if l1_cap <= 0.0:
        return np.zeros_like(v, dtype=float)

    sgn_v = np.sign(v)
    abs_v = np.abs(v)
    b_lo = 0.0
    b_hi = float(np.max(abs_v))
    for _ in range(50):
        mid = 0.5 * (b_lo + b_hi)
        cand = np.clip(sgn_v * np.maximum(abs_v - mid, 0.0), lo, hi)
        if float(np.sum(np.abs(cand))) > l1_cap:
            b_lo = mid
        else:
            b_hi = mid
    return np.clip(sgn_v * np.maximum(abs_v - b_hi, 0.0), lo, hi)


def solve_3d_mvo_l1_step(
    cov_tilde: np.ndarray,
    mu_tilde: np.ndarray,
    w_prev: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    lam: float = 2.0,
    kappa: float = 2.0,
    cost_rate: float = 0.0003,
    gross_lev_cap: float = 1.5,
    n_iter: int = 800,
) -> np.ndarray:
    """
    Solve the exact 3D joint convex MVO + L1 rebalance step via deterministic 2-block ADMM:
      min_{w in C}  (lam / 2) * w^T cov_tilde w - w^T mu_tilde + kappa * cost_rate * ||w - w_prev||_1
      s.t.  C = {lo_i <= w_i <= hi_i, ||w||_1 <= gross_lev_cap}
    """
    n = len(mu_tilde)
    w_p = np.asarray(w_prev, dtype=float)
    mu_v = np.asarray(mu_tilde, dtype=float)
    c_pen = float(kappa * cost_rate)

    diag_cov = np.maximum(np.diag(cov_tilde), 1e-12)
    rho = max(float(lam) * float(np.sqrt(float(np.min(diag_cov)) * float(np.max(diag_cov)))) * 0.5, 1e-4)
    h_mat = float(lam) * cov_tilde + 2.0 * rho * np.eye(n)
    h_mat = 0.5 * (h_mat + h_mat.T)
    l_chol = np.linalg.cholesky(h_mat)
    l_chol_t = l_chol.T

    w = _project_signed_l1_box(w_p, lo, hi, gross_lev_cap)
    z1 = w - w_p
    z2 = w.copy()
    u1 = np.zeros(n, dtype=float)
    u2 = np.zeros(n, dtype=float)
    thresh = c_pen / rho

    for k in range(n_iter):
        z1_prev = z1
        z2_prev = z2

        rhs = mu_v + rho * (w_p + z1 - u1 + z2 - u2)
        y = np.linalg.solve(l_chol, rhs)
        w = np.linalg.solve(l_chol_t, y)

        v1 = w - w_p + u1
        z1 = np.sign(v1) * np.maximum(np.abs(v1) - thresh, 0.0)

        v2 = w + u2
        z2 = _project_signed_l1_box(v2, lo, hi, gross_lev_cap)

        u1 = u1 + (w - w_p - z1)
        u2 = u2 + (w - z2)

        if (k + 1) % 10 == 0:
            p_res = max(float(np.max(np.abs(w - w_p - z1))), float(np.max(np.abs(w - z2))))
            d_res = max(float(np.max(np.abs(z1 - z1_prev))), float(np.max(np.abs(z2 - z2_prev))))
            if p_res < 1e-9 and d_res < 1e-9:
                break

    return _project_signed_l1_box(z2, lo, hi, gross_lev_cap)


def solve_3d_mvo_l1_softcom_step(
    cov_tilde: np.ndarray,
    mu_tilde: np.ndarray,
    w_prev: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    com_mask: np.ndarray,
    com_l1_cap: float,
    lam: float = 2.0,
    kappa: float = 2.0,
    cost_rate: float = 0.0003,
    gross_lev_cap: float = 1.5,
    n_iter: int = 1200,
) -> np.ndarray:
    """
    Solve the exact 3D joint convex MVO + L1 + soft Commodity gross L1 cap via
    deterministic 3-block consensus ADMM:
      min_{w in C}  (lam / 2) * w^T cov_tilde w - w^T mu_tilde + kappa * cost_rate * ||w - w_prev||_1
      s.t.  lo_i <= w_i <= hi_i,  ||w||_1 <= gross_lev_cap,  sum_{i in Com} |w_i| <= com_l1_cap
    """
    n = len(mu_tilde)
    w_p = np.asarray(w_prev, dtype=float)
    mu_v = np.asarray(mu_tilde, dtype=float)
    c_pen = float(kappa * cost_rate)
    cm = np.asarray(com_mask, dtype=bool)
    lo_com = lo[cm]
    hi_com = hi[cm]

    diag_cov = np.maximum(np.diag(cov_tilde), 1e-12)
    rho = max(float(lam) * float(np.sqrt(float(np.min(diag_cov)) * float(np.max(diag_cov)))) * 0.5, 1e-4)
    h_mat = float(lam) * cov_tilde + 3.0 * rho * np.eye(n)
    h_mat = 0.5 * (h_mat + h_mat.T)
    l_chol = np.linalg.cholesky(h_mat)
    l_chol_t = l_chol.T

    w = _project_signed_l1_box(w_p, lo, hi, gross_lev_cap)
    z1 = w - w_p
    z2 = w.copy()
    z3 = w.copy()
    z3[cm] = _project_signed_l1_box(z3[cm], lo_com, hi_com, com_l1_cap)
    u1 = np.zeros(n, dtype=float)
    u2 = np.zeros(n, dtype=float)
    u3 = np.zeros(n, dtype=float)
    thresh = c_pen / rho

    for k in range(n_iter):
        z1_prev = z1
        z2_prev = z2
        z3_prev = z3

        rhs = mu_v + rho * ((w_p + z1 - u1) + (z2 - u2) + (z3 - u3))
        y = np.linalg.solve(l_chol, rhs)
        w = np.linalg.solve(l_chol_t, y)

        v1 = w - w_p + u1
        z1 = np.sign(v1) * np.maximum(np.abs(v1) - thresh, 0.0)

        z2 = _project_signed_l1_box(w + u2, lo, hi, gross_lev_cap)

        v3 = (w + u3).copy()
        v3[cm] = _project_signed_l1_box(v3[cm], lo_com, hi_com, com_l1_cap)
        z3 = v3

        u1 = u1 + (w - w_p - z1)
        u2 = u2 + (w - z2)
        u3 = u3 + (w - z3)

        if (k + 1) % 10 == 0:
            p_res = max(
                float(np.max(np.abs(w - w_p - z1))),
                float(np.max(np.abs(w - z2))),
                float(np.max(np.abs(w - z3))),
            )
            d_res = max(
                float(np.max(np.abs(z1 - z1_prev))),
                float(np.max(np.abs(z2 - z2_prev))),
                float(np.max(np.abs(z3 - z3_prev))),
            )
            if p_res < 1e-9 and d_res < 1e-9:
                break

    out = _project_signed_l1_box(z2, lo, hi, gross_lev_cap)
    out[cm] = _project_signed_l1_box(out[cm], lo_com, hi_com, com_l1_cap)
    return out


def build_3d_mvo_weights(
    signals_df: pd.DataFrame,
    vols_df: pd.DataFrame,
    cov_arr: np.ndarray,
    rho_series: pd.Series,
    assets: List[str] = GOLDEN10_ASSETS,
    target_vol: float = 0.10,
    single_asset_cap: float = 0.35,
    gross_lev_cap: float = 1.5,
    lam: float = 2.0,
    kappa: float = 2.0,
    cost_rate: float = 0.0003,
    sign_consistent: bool = False,
    theta_df: Optional[pd.DataFrame] = None,
    com_l1_cap: Optional[float] = None,
    vol_match_bounds: Optional[Tuple[float, float]] = None,
    target_mode: str = "diag",
) -> pd.DataFrame:
    """
    Strictly causal daily 3D Joint Convex MVO + L1 Portfolio Builder.
    Exact scale-aligned expected return vector ensures rho = 1.0 embeds 2D Vol-Parity.
    Applies mandatory unshrunk-covariance downscale-only crisis vol brake (<= target_vol).
    """
    S = signals_df[assets].values.astype(float)
    V = vols_df[assets].values.astype(float)
    RHO = np.asarray(rho_series.values, dtype=float)
    TH = theta_df[assets].values.astype(float) if theta_df is not None else np.ones_like(S, dtype=float)
    T, N = S.shape
    com_mask = np.array([ASSET_CLASS[a] == "Commodity" for a in assets], dtype=bool)
    risk_budget_per_asset = target_vol / np.sqrt(float(N))

    W_out = np.zeros((T, N), dtype=float)
    w_prev = np.zeros(N, dtype=float)

    for t in range(T):
        sig_t = np.nan_to_num(S[t], nan=0.0)
        vol_t = np.clip(np.nan_to_num(V[t], nan=0.15), 0.04, 0.90)
        th_t = np.nan_to_num(TH[t], nan=1.0)
        cov_raw = cov_arr[t]
        cov_tilde = shrink_cov_matrix(cov_raw, float(RHO[t]), target_mode=target_mode)

        mu_tilde = float(lam) * risk_budget_per_asset * (vol_t * th_t * sig_t)

        if sign_consistent:
            lo = np.where(sig_t > 0.0, 0.0, np.where(sig_t < 0.0, -single_asset_cap, 0.0))
            hi = np.where(sig_t > 0.0, single_asset_cap, np.where(sig_t < 0.0, 0.0, 0.0))
        else:
            lo = np.full(N, -single_asset_cap, dtype=float)
            hi = np.full(N, single_asset_cap, dtype=float)

        # Optional capped ex-ante vol-matching scalar (Scenario A contingency)
        if vol_match_bounds is not None and float(np.sum(np.abs(sig_t))) > 1e-8:
            w_vp = np.clip(risk_budget_per_asset * (th_t * sig_t) / vol_t, -single_asset_cap, single_asset_cap)
            gv = float(np.sum(np.abs(w_vp)))
            if gv > gross_lev_cap and gv > 1e-12:
                w_vp = w_vp * (gross_lev_cap / gv)
            sig_vp = float(np.sqrt(max(float(w_vp @ (cov_raw @ w_vp)), 0.0)))

            w_3d_raw = np.linalg.solve(float(lam) * cov_tilde, mu_tilde)
            w_3d_raw = _project_signed_l1_box(w_3d_raw, lo, hi, gross_lev_cap)
            if com_l1_cap is not None:
                w_3d_raw[com_mask] = _project_signed_l1_box(
                    w_3d_raw[com_mask], lo[com_mask], hi[com_mask], com_l1_cap
                )
            sig_3d = float(np.sqrt(max(float(w_3d_raw @ (cov_raw @ w_3d_raw)), 0.0)))
            if sig_3d > 1e-5 and sig_vp > 1e-5:
                g_t = float(np.clip(sig_vp / sig_3d, vol_match_bounds[0], vol_match_bounds[1]))
                mu_tilde = g_t * mu_tilde

        if com_l1_cap is not None:
            w_new = solve_3d_mvo_l1_softcom_step(
                cov_tilde=cov_tilde,
                mu_tilde=mu_tilde,
                w_prev=w_prev,
                lo=lo,
                hi=hi,
                com_mask=com_mask,
                com_l1_cap=com_l1_cap,
                lam=lam,
                kappa=kappa,
                cost_rate=cost_rate,
                gross_lev_cap=gross_lev_cap,
            )
        else:
            w_new = solve_3d_mvo_l1_step(
                cov_tilde=cov_tilde,
                mu_tilde=mu_tilde,
                w_prev=w_prev,
                lo=lo,
                hi=hi,
                lam=lam,
                kappa=kappa,
                cost_rate=cost_rate,
                gross_lev_cap=gross_lev_cap,
            )

        # Mandatory unshrunk covariance downscale-only crisis vol brake
        sig_p = float(np.sqrt(max(float(w_new @ (cov_raw @ w_new)), 0.0)))
        if sig_p > target_vol and sig_p > 1e-8:
            w_new = w_new * (target_vol / sig_p)

        W_out[t] = w_new
        w_prev = w_new

    return pd.DataFrame(W_out, index=signals_df.index, columns=assets)
