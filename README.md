# Cross-Market Causal Trend-Following, HMM Regime Detection & Meta-Labeling (`SPY`, `^N225`, `^HSI`)

A strictly causal, zero-look-ahead-bias quantitative research framework evaluating discretionary **Moving-Average Clock Angle + Ribbon Consolidation/Opening + Deduction Price (均线扣抵)** trend-following rules combined with **Walk-Forward LightGBM ensembles**, **Causal 3-State Gaussian HMM regime filtering**, **Two-Stage Meta-Labeling**, and **country-localized macro signals** across three equity indices (**US SPY**, **Japan Nikkei 225**, and **Hong Kong Hang Seng**, `1993–2026`; `2004–2026` strict out-of-sample).

> **Research Integrity Principle:** Every pipeline passes **bit-exact (`0.00e+00`) end-to-end physical truncation audits** (deleting all future rows and retraining HMM + feature funnel + ML models from scratch) and **Block Sign-Flip Permutation Tests**. We report both successes and failures honestly—including Inner-CV model selections that underperformed out-of-sample and structural regime traps—without post-hoc cherry-picking.

---

## Visual Highlights

| Phase 1 (V2): Credit-Spread Multi-Horizon Ensemble on US SPY | Phase 2 (V3): Strictly Causal 3-State HMM Market Weather |
| :---: | :---: |
| ![V2 Equity and Drawdown](outputs/v2_fig1_equity_drawdown_comparison.png) | ![Causal 3-State HMM Weather Regimes](outputs/v3_fig1_hmm_weather_regimes.png) |

| Route 1 Upgrades: Country Macro + 13W T-Bill + Full Override (`SPY`, `^N225`, `^HSI`) | Ablation Ladder, 3x3 Override Action Matrix & Country Drivers |
| :---: | :---: |
| ![Route 1 Three Upgrades Equity and Drawdown](outputs/r1_upgrades_fig1_equity_dd.png) | ![Ablation Ladder and Override Telemetry](outputs/r1_upgrades_fig2_ablation_and_override.png) |

---

## Master Out-of-Sample Summary (`2004–2026`, `3 bps` Single-Sided Cost)

Primary metric is **Excess Sharpe over the 13-week US Treasury Bill (`DGS3MO`, `t-1` lagged)**; values in parentheses show `Raw Sharpe (Rf=0%)`. *(Note: Japan `^N225` is JPY-denominated; the `TBill` column applies a uniform USD-collateral / FX-hedged cash assumption for controlled cross-market comparison, while the zero-tuning blind test evaluates `^N225` at `Rf=0%`.)*

| Market | Strategy / Variant | Cash Rule | CAGR | Primary Sharpe *(Raw)* | Max DD | Calmar | Equal-Exp MC % | L / Flat / S (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **US SPY** | Buy & Hold | — | 10.28% | 0.520 *(0.618)* | -55.19% | 0.186 | — | 100.0 / 0.0 / 0.0 |
| | Pure Human Vibe Rules (`M1`) | 0% | 0.90% | 0.014 *(0.136)* | -30.08% | 0.030 | 22.5% | 62.7 / 18.0 / 19.3 |
| | V1 Baseline (Monotone LightGBM) | 0% | 7.57% | 0.407 *(0.515)* | -43.56% | 0.174 | 27.0% | 94.1 / 2.5 / 3.3 |
| | **V2 Champion** (`Vibe + Credit`) | 0% | 9.36% | **0.626 *(0.772)*** | -32.48% | 0.288 | **98.5%** | 95.5 / 4.5 / 0.0 |
| | **V2 Champion** (`Vibe + Credit`) | 13W T-Bill | **9.69%** | **0.651 *(0.796)*** | -31.75% | 0.305 | **99.0%** | 95.5 / 4.5 / 0.0 |
| | V3 Meta (`HMM + Credit + VIX`, Inner-CV\*) | 0% | 7.63% | 0.483 *(0.621)* | -36.86% | 0.207 | 67.5% | 95.5 / 4.5 / 0.0 |
| | R1 Veto (`Rule M1 + CountryMacro`) | 13W T-Bill | 6.03% | 0.485 *(0.685)* | **-20.20%** | 0.298 | 88.0% | 60.6 / 37.4 / 2.0 |
| | **R1 FullAuth** (`Rule M1 + LocalHMM`) | 13W T-Bill | 8.06% | **0.550 *(0.702)*** | -21.66% | **0.372** | 88.5% | 92.6 / 7.4 / 0.0 |
| **Japan `^N225`** | Buy & Hold (`Rf=0%` blind / `ExSh`) | — | 7.82% | 0.362 *(0.441)* | -61.37% | 0.127 | — | 100.0 / 0.0 / 0.0 |
| | Pure Human Vibe Rules (`M1`) | 0% | 0.94% | 0.046 *(0.144)* | -51.37% | 0.018 | 66.5% | 49.9 / 22.3 / 27.8 |
| | V2 Champion (US Credit — mismatched) | 0% | 2.36% | — *(0.225)* | -41.86% | 0.056 | 29.5% | 67.7 / 24.1 / 8.3 |
| | V3 Meta (`HMM + US Credit + VIX`) | 0% | 5.33% | — *(0.447)* | -35.70% | 0.149 | 89.5% | 47.8 / 50.1 / 2.1 |
| | R1 Veto (`Rule M1 + JP USDJPY/JGB`) | 13W T-Bill | 2.72% | 0.131 *(0.262)* | -41.16% | 0.066 | 65.5% | 48.2 / 35.2 / 16.6 |
| | R1 FullAuth (`Rule M1 + LocalHMM`) | 13W T-Bill | 3.62% | 0.190 *(0.311)* | -49.24% | 0.074 | 50.5% | 66.5 / 23.2 / 10.3 |
| **HK `^HSI`** | Buy & Hold | — | 2.43% | 0.140 *(0.220)* | -65.18% | 0.037 | — | 100.0 / 0.0 / 0.0 |
| | Pure Human Vibe Rules (`M1`) | 0% | 4.24% | 0.218 *(0.317)* | -40.21% | 0.106 | 94.5% | 43.9 / 21.8 / 34.3 |
| | V2 Champion (US Credit — mismatched) | 0% | 1.32% | 0.050 *(0.162)* | -45.26% | 0.029 | 31.0% | 90.9 / 9.1 / 0.0 |
| | R1 Veto (`Rule M1 + LocalHMM`) | 13W T-Bill | **5.29%** | 0.503 *(0.761)* | -13.58% | 0.390 | 99.5% | 24.7 / 71.2 / 4.1 |
| | **R1 Veto** (`Rule M1 + CN/HK Macro`) | 13W T-Bill | 5.23% | **0.507 *(0.772)*** | **-13.06%** | **0.401** | **100.0%** | 25.3 / 68.6 / 6.0 |
| | R1 FullAuth (`Rule M1 + CN/HK Macro`) | 13W T-Bill | 3.34% | 0.177 *(0.322)* | -47.11% | 0.071 | 77.5% | 82.0 / 18.0 / 0.0 |

*\*On SPY, strict Historical Inner-CV Plateau selection chose `V3_Meta_HMM_Credit_VIX` (`0.1206` vs `0.1191` for `HMM + Credit`), which achieved lower OOS Calmar (`0.207` vs `0.328`). Full tables live in `outputs/phase2_comparison_table.csv`, `outputs/asia_*_comparison.csv`, `outputs/route1_comparison_all_markets.csv`, and `outputs/r1_upgrades_comparison.csv`.*

---

## Key Empirical Findings

1. **Smart-Money Macro Localization Matters:** US Moody's corporate credit spreads (`BAA10Y`, `AAA10Y`) drive strong crisis defense and timing skill on `SPY` (`ExSharpe 0.651`, `99.0%` MC percentile with T-Bills), but degrade Asian blind tests (`29.5%–31.0%` MC). Replacing them with local drivers—**Japan MOF daily JGB yield curve + `USD/JPY` Carry-Unwind shocks**, and **HK/China `USD/CNY` + `USD/HKD` peg pressure + Shanghai Composite volatility**—restores strong risk-adjusted performance (e.g., `HSI` `Calmar 0.401`, `MaxDD -13.06%`, `MC 100.0%`).
2. **ML "Bull Inertia" & Double-ML Sample Halving:** When Model 1 is a learned tree model on drift-positive equities, it collapses into a near-permanent long bias (`98.6%` long on `SPY`, `93.6%` long on `^HSI`), and two-stage ML nesting halves usable history for Model 2 (narrowing Inner-CV margins to `~0.0015`). Using **zero-training, drift-free structural rules as Model 1** expands Model 2's active training set by `+25.1%` (adding `1,202` mean short proposal days on `SPY`) and widens Inner-CV separation by ~50x.
3. **Veto-Only Authority Is a Structural Shield:** Granting Model 2 full override authority (`Confirm / Veto / Reverse / Solo-Entry`) excels in the secular US bull market (`SPY Calmar 0.372`), yet immediately re-introduces bull inertia in bear-prone markets—reversing `28.2%` of rule-based `^HSI` short days into longs (`-0.472%` avg 20d return) and blowing `^HSI` max drawdown from `-13.06%` to `-47.11%`.
4. **Idle Cash Yield Prevents Double Penalization:** Under Excess Sharpe reporting over 13-week T-Bills, assuming `0%` idle cash double-penalizes defensive strategies that spend `37%–71%` of days flat. Crediting daily `DGS3MO` interest cleanly restores practical comparability (`HSI R1_Veto_LocalHMM`: `ExSharpe 0.380 → 0.503`).

---

## Anti-Leakage & Statistical Verification

| Phase / Pipeline | Physical Truncation Test (`hmm_cache=None`) | Max Discrepancy | Block Sign-Flip Permutation Test (Real vs Mean Shuffled) |
| :--- | :--- | :---: | :---: |
| **V1 Baseline (`SPY`)** | 25 feature dates + 5 full retrains | **`0.00e+00`** | `0.515` vs `-0.168` (Raw, 5 seeds) — **PASS** |
| **V2 Credit Ensemble (`SPY`)** | 25 feature dates + 5 full retrains | **`0.00e+00`** | `0.772` vs `-0.120` (Raw, 5 seeds) — **PASS** |
| **V3 HMM + Meta (`SPY`)** | 5 full HMM + M1 + M2 retrains | **`0.00e+00`** | `0.483` vs `-0.490` (ExSh, 5 seeds) — **PASS** |
| **Asia Blind Tests (`^N225`, `^HSI`)** | Strict `allow_exact_matches=False` timezone merge + 2 retrains/mkt | **`0.00e+00`** | — |
| **Route 1 Standard Meta (3 Markets)** | 12 full retrains (`2 dates × 2 variants × 3 markets`) | **`0.00e+00`** | `0.332` vs `-0.101` (`SPY` ExSh, 3 seeds) — **PASS** |
| **Route 1 Three Upgrades (3 Markets)** | 6 full retrains (`2 dates × 3 markets`, raw CSV) | **`0.00e+00`** | `0.504` vs `-0.189` (`SPY` ExSh, 3 seeds) — **PASS** |

---

## Repository Structure

```text
├── src/
│   ├── fetch_data.py, fetch_macro_data.py       # SPY, CBOE VIX, FRED credit/rates/USD (PIT t-1 lagged)
│   ├── fetch_asia_data.py, fetch_local_asia_macro.py  # ^N225, ^HSI, HKMA FX/HIBOR, MOF JGB, SSE
│   ├── features.py, features_v2.py, features_local_macro.py  # Clock angles, ribbon, deduction, local macro
│   ├── feature_selection.py                     # Causal 4-stage stationarity & collinearity funnel
│   ├── hmm_regime.py                            # Deterministic Rabiner-scaled 3-state causal Gaussian HMM
│   ├── strategies.py, strategies_v2.py          # Pure human rules, V1 monotone & V2 forward-Sharpe ensembles
│   ├── strategies_v3_meta.py                    # Two-stage ML+HMM Meta-Labeling & V2.5 control
│   ├── strategies_route1_meta.py                # Standard Meta-Labeling (Rule M1 + 100%-history M2)
│   ├── strategies_route1_fullauth.py            # T-Bill-aware Veto-Only vs Full-Override Model 2
│   ├── backtest.py, metrics_hf.py, sanity_tests.py  # Backtest engine (optional T-Bill cash), MC & audits
│   └── visualize*.py                            # Diagnostic & interpretability figure generators
├── run_project.py                               # Phase 0: V1 baseline pipeline
├── run_phase1_v2.py                             # Phase 1: V2 cross-market ensemble + ablation
├── run_phase2_v3.py                             # Phase 2: V3 causal HMM + Meta-Labeling
├── run_asia_blind_test.py                       # Zero-tuning blind transfer to ^N225 and ^HSI
├── run_route1_experiment.py                     # Route 1: Rule M1 + Local/Global HMM M2 (3 markets)
├── run_r1_three_upgrades.py                     # Controlled ablation: Local macro + T-Bill + Full Override
├── data/                                        # Cleaned point-in-time CSVs (1993–2026)
├── outputs/                                     # Verified tables, JSON metrics, trades & 18 PNG charts
└── docs/                                        # Full phase-by-phase research reports (Chinese)
```

### Documentation Index
- **Phase Reports (`docs/`):**
  - [`docs/01_v1_baseline_report.md`](docs/01_v1_baseline_report.md) — V1 Pure K-Line Vibe Baseline
  - [`docs/02_v2_credit_ensemble_report.md`](docs/02_v2_credit_ensemble_report.md) — V2 Credit-Spread & Forward-Sharpe Ensemble
  - [`docs/03_v3_hmm_meta_report.md`](docs/03_v3_hmm_meta_report.md) — V3 Causal 3-State HMM & Two-Stage Meta-Labeling
  - [`docs/04_asia_blind_transfer_report.md`](docs/04_asia_blind_transfer_report.md) — Zero-Tuning Blind Transfer (`^N225`, `^HSI`)
  - [`docs/05_route1_standard_meta_report.md`](docs/05_route1_standard_meta_report.md) — Route 1 Standard Meta-Labeling (3 Markets)
  - [`docs/06_route1_three_upgrades_report.md`](docs/06_route1_three_upgrades_report.md) — Local Macro + T-Bill Cash + Full Override Ablation
- **Research Logs:** [`ITERATION_NOTES.md`](ITERATION_NOTES.md) · [`RESEARCH_CHECKPOINT.md`](RESEARCH_CHECKPOINT.md) · [`OPEN_ISSUES.md`](OPEN_ISSUES.md) · [`STRATEGY_PLAIN_NOTES.md`](STRATEGY_PLAIN_NOTES.md)

---

## Reproduction

All cleaned CSVs are bundled in `data/`, so every experiment reproduces offline with zero network calls:

```bash
pip install -r requirements.txt

python run_project.py             # V1 Baseline (SPY)
python run_phase1_v2.py           # V2 Cross-Market Ensemble (SPY)
python run_phase2_v3.py           # V3 Causal HMM + Meta-Labeling (SPY)
python run_asia_blind_test.py     # Zero-Tuning Blind Test (^N225 & ^HSI)
python run_route1_experiment.py   # Route 1 Standard Meta-Labeling (3 Markets)
python run_r1_three_upgrades.py   # Local Macro + 13W T-Bill + Full Override Ablation
```

*(Optionally set `ARTIFACT_DIR=/path/to/dir` to mirror generated PNG charts to an external folder.)*

---

## Methodological Limitations & Next Steps

- **Adaptive Research Bias:** While automated code audits guarantee zero look-ahead bias (`0.00e+00`), human inspection across `2004–2026` `SPY`, `^N225`, and `^HSI` means future architectural changes must be validated on untouched assets/periods (e.g., European equities, Treasuries `IEF`, gold `GLD`, commodities).
- **Single-Asset Convexity Ceiling:** Pure trend-following on a single secularly bullish equity index structurally lags Buy & Hold in bull markets; natural next steps are multi-asset crisis-alpha portfolios and tail-insurance overlays.
- **License / Disclaimer:** Research and educational code only — not investment advice.
