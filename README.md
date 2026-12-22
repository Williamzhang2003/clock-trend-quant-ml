# Cross-Market & Multi-Asset Causal Trend-Following CTA (`clock-trend-quant-ml`)

**[English](README.md) | [简体中文](README_zh.md)**

A strictly causal, zero-look-ahead-bias quantitative research framework that evolves discretionary **Moving-Average Clock Angle + Ribbon Consolidation/Opening + Deduction Price (均线扣抵)** trend-following rules into a full **22.4-year Multi-Asset CTA pipeline** (`2004–2026`):

- **Part 1 — Single-Asset Equities (`SPY`, `^N225`, `^HSI`)**: Walk-Forward LightGBM ensembles, strictly causal 3-state Gaussian HMM weather filtering, two-stage Meta-Labeling, and country-localized macro signals.
- **Part 2 — Multi-Asset CTA (`Golden 10+1`, Locked `2019–2026` Holdout Vault)**: Cross-asset pooled **odd-symmetric ML trend engine (Model 1)**, **pure-math 3D joint convex MVO + $L_1$ friction optimization (Model 2)**, pre-registered ballot freeze, and a **single one-shot Holdout unlock (`2019-01-02 → 2026-05-18`)** with zero post-unlock retuning.

> **Research Integrity Principle:** Every pipeline passes **bit-exact (`0.00e+00`) end-to-end physical truncation audits** (physically deleting all future price/macro rows and retraining HMM + feature funnel + ML + optimizer from scratch), **odd-symmetry unit tests (`0.00e+00`)**, **ADMM vs `cvxpy.CLARABEL` convex solver checks (`1.48e-08`)**, and **Block Sign-Flip Permutation Tests**. Both strengths and out-of-sample decay are reported honestly with zero cherry-picking.

---

## Visual Highlights

| Part 2 Finale (`2004–2026`): Dev vs One-Shot Unlocked Holdout | Crisis Smile, Tail Convexity, Holdout Attribution & FOF Test |
| :---: | :---: |
| ![Part 2 Finale Equity and Holdout](outputs/part2_phaseD_fig1_finale_equity_and_holdout.png) | ![Crisis Smile and FOF Test](outputs/part2_phaseD_fig2_crisis_smile_and_fof.png) |

| Step 1: Pooled Odd-Symmetric ML Trend Engine (`D1..D1234 × M1..M3`) | Step 2: Pure-Math 3D Joint Convex MVO Shrinkage Plateau |
| :---: | :---: |
| ![ML Model 1 Ablation](outputs/part2_ml_m1_fig1_ablation_and_equity_dev.png) | ![3D MVO Shrinkage Plateau](outputs/part2_step2_3d_fig1_plateau_and_equity_dev.png) |

---

## Part 2 Headline Results: `Golden 10+1` Multi-Asset CTA

**Universe:** `SPY`, `HSI (t-1)`, `UST10Y`, `USDJPY (t-1)`, `GC1`, `CO1`, `HG1`, `S1`, `LC1`, `SB1` + `13W US T-Bill` (`1996-10-31 → 2026-05-18`).  
**Discipline:** All development (`2004–2018`) froze a single primary champion **`C1 = D123__M1_SymRidge + Q2a_3D_FixRho_075`** and three read-only ablation controls (`C2–C4`) *before* executing the sole `--unlock-vault` run on `2019-01-02 → 2026-05-18`.

### 1. Core Performance (`3 bps` single-sided cost, `ExSh` over 13W T-Bill)

| Strategy (`1.5x` cap) | Dev `ExSh` (04–18) | **Holdout `ExSh` (19–26)** | **Full `ExSh` (04–26)** | Holdout MaxDD | Holdout Calmar | Full MaxDD | Full Calmar |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C1`: `D123_ML + Q2a (3D)`** *(Champion)* | **0.818** | 0.314 | **0.662** | **-5.39%** | **0.815** | **-9.27%** | **0.591** |
| `C2`: `M4_Dyn + Q2a (3D)` | 0.824 | 0.314 | 0.668 | -5.39% | 0.815 | -9.27% | 0.602 |
| `C3`: `D123_ML + Q0 (2D)` | 0.800 | 0.326 | 0.654 | -6.20% | 0.739 | -10.39% | 0.553 |
| `C4`: `A5_Formula + Q0 (2D)` | 0.677 | **0.470** | 0.612 | -8.04% | 0.710 | -12.04% | 0.476 |
| `Static_VolParity_1.5x` | 0.647 | 1.138 | 0.811 | -20.75% | 0.689 | -29.74% | 0.319 |
| `Benchmark_60_40` | 0.566 | 0.715 | 0.618 | -21.55% | 0.508 | -32.09% | 0.251 |
| `SPY_Buy_Hold` | 0.427 | 0.785 | 0.550 | -33.72% | 0.522 | -55.19% | 0.197 |

*Full 22.4-year OLS Alpha of `C1` vs `60/40`: **`+3.64%/yr` (`t = +3.07`, `Beta = +0.011`, `R² = 0.000`)**, with **`9 / 10` assets profitable**.*

### 2. Crisis Smile (7 / 7 Positive!) & FOF Enhancement (`75% 60/40 + 25% C1`)

- **Crisis Alpha across all 7 major stress regimes:** `2008 GFC (+12.03%)`, `2011 Euro (+2.48%)`, `2014–16 Commodities (+19.08%)`, `2018 Hike (+0.01%)`, **`2020 COVID Crash (+3.03%` vs `60/40 -17.98%`, `SPY -33.40%`)**, **`2022 Inflation Bear (+9.98%` vs `60/40 -21.13%`, `SPY -24.06%`)**.
- **Worst 10% SPY months (`Holdout`, `n=9`):** `C1 = +1.05%/mo` (**`77.8%` win rate**) vs `60/40 = -4.75%/mo`, `SPY = -7.74%/mo`.
- **FOF Allocation (`75% 60/40 + 25% C1`, Dev-only vol ratio `1.731x`):** Beats `100% 60/40` on `ExSh`, `MaxDD`, and `Calmar` in **all three periods** — **Holdout:** `ExSh 0.715 → 0.774`, `MaxDD -21.55% → -13.17%`, `Calmar 0.508 → 0.740`; **Full 22.4y:** `CAGR 8.05% → 8.25%`, `ExSh 0.618 → 0.781`, `MaxDD -32.09% → -22.68%`, `Underwater 709d → 494d`.

### 3. Honest Holdout Post-Mortem: Why Did `C1` Drop from `0.818 → 0.314`?
1. **Higher Risk-Free Hurdle & V-Shaped Short Whipsaws:** Average 13W T-Bill rate doubled from `1.27%` (`04–18`) to `2.79%` (`19–26`, peaking at `5.37%` in 2023). `C1`'s **long leg stayed strong (`+4.53%/yr` vs Dev `+4.38%/yr`)**, while the **short leg lost `-2.85%/yr`** in sharp V-shaped reversals.
2. **2021 High-Vol Commodity Melt-Up:** `D123__M1_SymRidge` learned a heavy `core * hmm_p_whipsaw` brake (`-0.0283`) from 1999–2020 data, causing it to under-size high-volatility trending commodities in 2021 (`+1.35%` vs `C4 +7.30%`).
3. **Simplicity vs ML Decay (Winner's Curse):** Over the full 22.4y window, `C1` outperforms pure-formula `C4` (`ExSh 0.662 vs 0.612`, `Calmar 0.591 vs 0.476`), yet in the untouched 7.4y Holdout, **zero-parameter `C4` retained `69.4%` of its Dev Sharpe (`0.470`) vs `38.4%` for ML `C1` (`0.314`)**. Gentle 3D shrinkage (`Q2a`) consistently reduced drawdowns vs 2D `Q0` in both Dev (`-10.39% → -9.27%`) and Holdout (`-6.20% → -5.39%`).

*(Exploratory appendices retained in `docs/`: Phase B orthogonal multi-alpha reached `Dev ExSh 0.769–0.819`, and Phase C blind transfer onto `Global 28+1` preserved an identical pure skill spread `+0.191` vs `+0.172` over Static RP.)*

---

## Part 1 Summary: Single-Asset Equities (`2004–2026`, `3 bps`)

| Market | Best / Key Strategy | Cash Rule | CAGR | `ExSh` *(Raw)* | Max DD | Calmar |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **US `SPY`** | Buy & Hold | — | 10.28% | 0.520 *(0.618)* | -55.19% | 0.186 |
| | `V2_Champion` (`Vibe + Credit`) | 13W T-Bill | **9.69%** | **0.651 *(0.796)*** | -31.75% | 0.305 |
| | `R1_Veto_LocalHMM` *(Inner-CV blind)* | 13W T-Bill | 5.14% | 0.446 *(0.681)* | **-17.12%** | 0.300 |
| **Japan `^N225`** | Buy & Hold | — | 7.82% | 0.362 *(0.441)* | -61.37% | 0.127 |
| | `R1_Veto_LocalHMM` *(Inner-CV blind)* | 13W T-Bill | 2.30% | 0.100 *(0.237)* | -40.08% | 0.057 |
| **HK `^HSI`** | Buy & Hold | — | 2.43% | 0.140 *(0.220)* | -65.18% | 0.037 |
| | `R1_Veto_LocalHMM` *(Inner-CV blind)* | 13W T-Bill | **5.29%** | **0.503 *(0.761)*** | **-13.58%** | **0.390** |

---

## Anti-Leakage & Numerical Audits

| Audit Check | Scope | Result | Status |
| :--- | :--- | :---: | :---: |
| **Physical Truncation (Part 1)** | `V1`, `V2`, `V3`, Asia, Route 1 (`hmm_cache=None`) | **`0.00e+00`** | **PASS** |
| **Physical Truncation (Part 2)** | Stage 1–3, Phase A–C, Step 1–2, **Holdout (`2008/2020/2022`)** | **`0.00e+00`** | **PASS** |
| **Odd-Symmetry Unit Test** | All 12 ML Model 1 variants (`X_dir = 0`, `-X_dir`) | **`0.00e+00`** | **PASS** |
| **ADMM vs `cvxpy.CLARABEL` (`1e-12`)** | 5 stress dates × `Q2b`, `Q4a`, `Q6` | **`1.48e-08`** | **PASS** |
| **Block Sign-Flip Permutation** | `20d` blocks, 3 seeds (`D1234__M3`) | Mean **`+0.036`** | **PASS** |
| **Holdout Vault Physical Lock** | `--end-date 2020-01-01` without `--unlock-vault` | `ValueError` | **PASS** |

---

## Repository Structure

```text
├── src/
│   ├── fetch_data.py, fetch_macro_data.py, fetch_asia_data.py, fetch_local_asia_macro.py
│   ├── build_golden10_panel.py, build_global28_panel.py   # PIT multi-asset panels (zero bfill on FX)
│   ├── features*.py, feature_selection.py, hmm_regime.py  # Causal features & 3-state Gaussian HMM
│   ├── multi_asset_signals.py, multi_asset_alpha_v2.py    # Pure-math continuous & multi-style signals
│   ├── multi_asset_engine.py, multi_asset_3d_opt.py       # Cov brake, ERC, HRP, ADMM L1 & 3D MVO
│   ├── multi_asset_meta.py, multi_asset_ml_m1.py          # Meta-Sizing & odd-symmetric pooled ML M1
│   ├── strategies*.py, backtest.py, metrics_hf.py, sanity_tests.py
│   └── visualize*.py                                      # Diagnostic & publication chart generators
├── run_project.py / run_phase1_v2.py / run_phase2_v3.py   # Part 1: V1 / V2 / V3 (SPY)
├── run_asia_blind_test.py / run_route1_experiment.py / run_r1_three_upgrades.py
├── run_part2_60pt.py / run_part2_stage{1,2,3}.py          # Part 2: Signal, Risk & Meta foundations
├── run_part2_phase{A,B,C}.py                              # Multi-style, Multi-alpha & Global 28+1
├── run_part2_ml_m1.py / run_part2_step2_3d.py             # 60->80 pts: Symmetric ML M1 & 3D MVO
├── run_part2_phaseD_finale.py                             # One-shot unlocked 2019-2026 finale
├── data/                                                  # Bundled offline PIT CSVs (1993–2026)
├── outputs/                                               # CSV tables, JSON summaries & PNG charts
└── docs/                                                  # Full Chinese research reports (01–11 + appendices)
```

### Documentation Index (`docs/`)
- **Part 1:** [`01_v1`](docs/01_v1_baseline_report.md) · [`02_v2`](docs/02_v2_credit_ensemble_report.md) · [`03_v3`](docs/03_v3_hmm_meta_report.md) · [`04_asia`](docs/04_asia_blind_transfer_report.md) · [`05_route1`](docs/05_route1_standard_meta_report.md) · [`06_upgrades`](docs/06_route1_three_upgrades_report.md)
- **Part 2:** [`07_60pt_summary`](docs/07_part2_60pt_milestone_summary.md) · [`08_step1_ml_m1`](docs/08_part2_step1_ml_m1_report.md) · [`09_step2_3d_mvo`](docs/09_part2_step2_3d_mvo_report.md) · [`10_phaseD_finale`](docs/10_part2_phaseD_finale_report.md) · [`11_phaseD_plain`](docs/11_part2_phaseD_plain_summary.md)
- **Appendices:** [`appendix_phaseB_multialpha`](docs/appendix_phaseB_multialpha_report.md) · [`appendix_phaseC_global28`](docs/appendix_phaseC_global28_report.md)

---

## Reproduction

All cleaned CSVs are bundled in `data/` for offline reproduction:

```bash
pip install -r requirements.txt

# Part 1 (Single-Asset Equities)
python run_project.py
python run_phase1_v2.py
python run_phase2_v3.py
python run_r1_three_upgrades.py

# Part 2 (Multi-Asset CTA — Dev Vault 2004-2018 locked by default)
python run_part2_stage1.py
python run_part2_stage2.py
python run_part2_stage3.py
python run_part2_ml_m1.py
python run_part2_step2_3d.py

# Part 2 Finale (explicitly unlocks 2019-2026 Holdout Vault)
python run_part2_phaseD_finale.py --end-date 2026-05-18 --unlock-vault
```

---

## Methodological Limitations & Disclaimer

- **Data Source Note:** Equity/FX/macro series rely on Yahoo Finance, FRED/HKMA, and Bloomberg-exported commodity ER indices (`Commodities Data.xlsx`); institutional-grade continuous futures roll data is a natural future upgrade.
- **Next Research Directions:** Combining orthogonal non-trend sleeves (Carry, Value, Short-Term Reversal as explored in Phase B) with dynamic universe selection (Phase C) to reduce short-leg V-reversal whipsaws.
- **Disclaimer:** Strictly for quantitative research and educational purposes — **not investment advice**.
