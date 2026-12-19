"""
Strictly Causal 3-State Gaussian Hidden Markov Model (`src/hmm_regime.py`)
for Market Weather / Regime Detection:
  - State 0: Calm Trend ("晴天" — low volatility, orderly price action)
  - State 1: Choppy / Divergent ("阴雨" — elevated volatility, whipsaw dispersion)
  - State 2: Crisis / Crash ("台风" — liquidity shock, VIX spike, credit widening)

STRICT ZERO LOOK-AHEAD GUARANTEE:
  1. Fit EM parameters + z-score scaler ONLY on historical training rows `<= train_end`.
  2. In validation & out-of-sample inference, execute ONLY causal Forward Filtering
     (`alpha[t] = P(S_t | X_{1:t})`) — NEVER Forward-Backward smoothing or Viterbi!
  3. Canonical centroid sorting guarantees State 0 < State 1 < State 2 ordering across
     all Walk-Forward years (zero label-switching).
"""
from typing import Tuple

import numpy as np
import pandas as pd


HMM_OBS_COLS = [
    "hmm_obs_ret1d",
    "hmm_obs_log_natr14",
    "hmm_obs_credit_shock20",
    "hmm_obs_vix_spike",
]

HMM_FEATURE_COLS = [
    "hmm_prob_calm",
    "hmm_prob_choppy",
    "hmm_prob_crisis",
    "hmm_crisis_delta_5d",
    "hmm_stress_expected",
]


def build_hmm_observations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the 4 strictly causal HMM observation columns on `df`:
      1. spy_ret_1d: log(Close[t] / Close[t-1])
      2. log_natr_14: log(ATR(14) / Close)
      3. credit_widening_shock_20d (already t-1 lagged FRED BAA10Y)
      4. vix_spike_ratio (CBOE VIX / MA60(VIX))
    """
    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()
    natr14 = (atr14 / close).clip(lower=1e-4)

    obs = pd.DataFrame(
        {
            "hmm_obs_ret1d": np.log(close / prev_close),
            "hmm_obs_log_natr14": np.log(natr14),
            "hmm_obs_credit_shock20": df["credit_widening_shock_20d"].astype(float),
            "hmm_obs_vix_spike": df["vix_spike_ratio"].astype(float),
        },
        index=df.index,
    )
    return obs


class CausalGaussianHMM:
    """
    Deterministic 3-state diagonal-covariance Gaussian HMM fitted with Rabiner-scaled
    Baum-Welch EM + sticky Dirichlet transition prior, and inferred via forward-only
    causal filtering.
    """

    def __init__(
        self,
        n_states: int = 3,
        max_iter: int = 60,
        tol: float = 1e-4,
        var_floor: float = 0.06,
        alpha_diag: float = 6.0,
        alpha_off: float = 0.25,
    ):
        self.n_states = n_states
        self.max_iter = max_iter
        self.tol = tol
        self.var_floor = var_floor
        self.alpha_diag = alpha_diag
        self.alpha_off = alpha_off

        self.mean_: np.ndarray = np.zeros(4)
        self.std_: np.ndarray = np.ones(4)
        self.pi_: np.ndarray = np.ones(n_states) / n_states
        self.A_: np.ndarray = np.eye(n_states)
        self.means_: np.ndarray = np.zeros((n_states, 4))
        self.vars_: np.ndarray = np.ones((n_states, 4))
        self.n_iter_: int = 0

    def _standardize(self, X_raw: np.ndarray) -> np.ndarray:
        Z = (X_raw - self.mean_) / self.std_
        return np.clip(Z, -5.0, 5.0)

    def _scaled_emissions(self, Z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute row-normalized emission likelihoods `emit` (max=1 per row) and `log_max`."""
        T, D = Z.shape
        K = self.n_states
        log_emit = np.empty((T, K), dtype=float)
        const_term = -0.5 * D * np.log(2.0 * np.pi)
        for k in range(K):
            v = self.vars_[k]
            diff = Z - self.means_[k]
            log_emit[:, k] = const_term - 0.5 * np.sum(np.log(v) + (diff * diff) / v, axis=1)
        log_max = np.max(log_emit, axis=1, keepdims=True)
        emit = np.exp(log_emit - log_max)
        return emit, log_max[:, 0]

    def _forward_scaled(self, emit: np.ndarray, log_max: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        T, K = emit.shape
        alpha = np.empty((T, K), dtype=float)
        c = np.empty(T, dtype=float)
        A = self.A_

        a0 = self.pi_ * emit[0]
        s0 = float(np.sum(a0))
        if s0 <= 1e-300:
            a0 = np.full(K, 1.0 / K)
            s0 = 1.0
        c[0] = s0
        alpha[0] = a0 / s0

        for t in range(1, T):
            at = (alpha[t - 1] @ A) * emit[t]
            st = float(np.sum(at))
            if st <= 1e-300:
                at = np.full(K, 1.0 / K)
                st = 1.0
            c[t] = st
            alpha[t] = at / st

        ll = float(np.sum(np.log(c)) + np.sum(log_max))
        return alpha, c, ll

    def _backward_scaled_train_only(self, emit: np.ndarray, c: np.ndarray) -> np.ndarray:
        """Used ONLY inside training `fit(X_train)` for Baum-Welch E-step."""
        T, K = emit.shape
        beta = np.empty((T, K), dtype=float)
        beta[-1] = 1.0
        A = self.A_
        eb = emit * 1.0  # local reference
        for t in range(T - 2, -1, -1):
            bt = A @ (eb[t + 1] * beta[t + 1])
            bt /= c[t + 1]
            beta[t] = bt
        return beta

    def fit(self, X_train_raw: np.ndarray) -> "CausalGaussianHMM":
        X = np.asarray(X_train_raw, dtype=float)
        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.maximum(np.std(X, axis=0, ddof=1), 1e-4)
        Z = self._standardize(X)
        T, D = Z.shape
        K = self.n_states

        stress = Z[:, 1] + Z[:, 3] + Z[:, 2] - 0.5 * Z[:, 0]
        q45, q85 = np.percentile(stress, [45.0, 85.0])
        masks = [
            stress <= q45,
            (stress > q45) & (stress <= q85),
            stress > q85,
        ]
        self.means_ = np.zeros((K, D), dtype=float)
        self.vars_ = np.ones((K, D), dtype=float)
        for k, mk in enumerate(masks):
            if np.sum(mk) >= 10:
                self.means_[k] = np.mean(Z[mk], axis=0)
                self.vars_[k] = np.maximum(np.var(Z[mk], axis=0), self.var_floor)
            else:
                self.vars_[k] = np.ones(D)

        self.pi_ = np.array([0.50, 0.35, 0.15], dtype=float)
        self.A_ = np.full((K, K), 0.03, dtype=float)
        np.fill_diagonal(self.A_, 0.94)

        prior_A = np.full((K, K), self.alpha_off, dtype=float)
        np.fill_diagonal(prior_A, self.alpha_diag)

        prev_ll = -np.inf
        for it in range(1, self.max_iter + 1):
            emit, log_max = self._scaled_emissions(Z)
            alpha, c, ll = self._forward_scaled(emit, log_max)
            beta = self._backward_scaled_train_only(emit, c)

            gamma = alpha * beta
            gamma_sum = np.sum(gamma, axis=1, keepdims=True)
            gamma = gamma / np.maximum(gamma_sum, 1e-300)

            # Vectorized expected transition counts:
            # xi_sum[i, j] = sum_t alpha[t, i] * A[i, j] * emit[t+1, j] * beta[t+1, j] / c[t+1]
            eb_scaled = (emit[1:] * beta[1:]) / c[1:, None]
            xi_sum = (alpha[:-1].T @ eb_scaled) * self.A_

            self.pi_ = np.clip(gamma[0] + 1e-3, 1e-6, None)
            self.pi_ /= np.sum(self.pi_)

            A_num = xi_sum + prior_A
            self.A_ = A_num / np.sum(A_num, axis=1, keepdims=True)

            nk = np.maximum(np.sum(gamma, axis=0), 1e-4)
            for k in range(K):
                w = gamma[:, k : k + 1]
                mu_k = np.sum(w * Z, axis=0) / nk[k]
                diff = Z - mu_k
                var_k = np.sum(w * (diff * diff), axis=0) / nk[k]
                self.means_[k] = mu_k
                self.vars_[k] = np.maximum(var_k, self.var_floor)

            self.n_iter_ = it
            if abs(ll - prev_ll) < self.tol:
                break
            prev_ll = ll

        # Canonical state ordering ascending by stress centroid:
        # State 0 = Calm, State 1 = Choppy, State 2 = Crisis
        centroids = (
            self.means_[:, 1] + self.means_[:, 3] + self.means_[:, 2] - 0.5 * self.means_[:, 0]
        )
        order = np.argsort(centroids)
        self.pi_ = self.pi_[order]
        self.A_ = self.A_[np.ix_(order, order)]
        self.means_ = self.means_[order]
        self.vars_ = self.vars_[order]
        return self

    def filter_causal(self, X_seq_raw: np.ndarray) -> np.ndarray:
        """
        Run STRICTLY CAUSAL forward filtering on `X_seq_raw` of shape (T, 4).
        Output `probs` of shape (T, 3) where `probs[t]` = P(S_t | X_{0:t}) depends
        ONLY on rows <= t.
        """
        Z = self._standardize(np.asarray(X_seq_raw, dtype=float))
        emit, log_max = self._scaled_emissions(Z)
        alpha, _, _ = self._forward_scaled(emit, log_max)
        return alpha


def fit_and_filter_hmm_slice(
    obs_df: pd.DataFrame,
    train_end_idx: int,
    eval_end_idx: int,
) -> pd.DataFrame:
    """
    Fit CausalGaussianHMM strictly on valid rows <= `train_end_idx`, then run causal
    forward filtering across all valid rows up to `eval_end_idx`.
    """
    sub = obs_df.iloc[: eval_end_idx + 1][HMM_OBS_COLS]
    valid_mask = ~sub.isna().any(axis=1).values
    valid_indices = np.where(valid_mask)[0]

    train_valid_mask = valid_mask[: train_end_idx + 1]
    X_train = sub.iloc[: train_end_idx + 1].values[train_valid_mask]

    hmm = CausalGaussianHMM(n_states=3).fit(X_train)

    X_eval = sub.values[valid_mask]
    probs_eval = hmm.filter_causal(X_eval)

    out = pd.DataFrame(np.nan, index=sub.index, columns=HMM_FEATURE_COLS, dtype=float)
    out.iloc[valid_indices, 0] = probs_eval[:, 0]  # hmm_prob_calm
    out.iloc[valid_indices, 1] = probs_eval[:, 1]  # hmm_prob_choppy
    out.iloc[valid_indices, 2] = probs_eval[:, 2]  # hmm_prob_crisis
    out["hmm_crisis_delta_5d"] = out["hmm_prob_crisis"] - out["hmm_prob_crisis"].shift(5)
    out["hmm_stress_expected"] = 0.5 * out["hmm_prob_choppy"] + 1.0 * out["hmm_prob_crisis"]
    return out
