<div align="center">

# 🩻 quant-autopsy

**Forensic quantitative finance toolkit & reproducible autopsies of why backtested alpha dies in live execution.**

🌐 **English** · [Türkçe](README.tr.md)

<br/>

![tests](https://img.shields.io/badge/tests-26%20passing-2ea44f?style=flat-square)
![python](https://img.shields.io/badge/python-3.11%2B-3776ab?style=flat-square&logo=python&logoColor=white)
![license](https://img.shields.io/badge/license-MIT-black?style=flat-square)
![data](https://img.shields.io/badge/data-100%25%20synthetic%20%2F%20reproducible-8b5cf6?style=flat-square)

</div>

---

> **Most open-source quant repositories show you cherry-picked 4.0 Sharpe equity curves.**  
> **This repository gives you the surgical tools and reproducible experiments to break them before you risk $1.**

Every module and case study in `quant-autopsy` is **100% synthetic, offline, deterministic**, and distilled from real quantitative post-mortems across probabilistic forecasting gates, Complex Adaptive System (CAS) market simulations, and cross-asset execution audits.

---

## 🔍 Forensic Validation Pipeline

```mermaid
flowchart LR
    S["📈 Signal / Strategy"] --> L["1. Leakage & Lookahead<br/>causal_expanding_median<br/>check_temporal_truncation"]
    L --> C["2. Calibration & Stylized Facts<br/>stylized_facts_audit · CRPS<br/>negative_control_gate · DSR"]
    C --> E["3. Execution Court<br/>VIP0 Taker/Maker · Latency<br/>symmetric_exit_shield"]
    E --> A["4. Safe Allocation & Shock<br/>spinu_erc_weights · QLIKE Cov<br/>RoughShockDetector (Lévy + Stiefel)"]
    A -->|All Gates Pass| OK["✅ Deployable Capital"]
    C -->|Uncalibrated / Noise| ZERO["🛑 Capital = 0.0"]
    E -->|Negative Net Edge| KILL["💀 Dead on Arrival"]
```

---

## 🧪 Reproducible Autopsy Suite (Verified Offline Outputs)

Run the entire suite in under 3 seconds via `PYTHONPATH=src:examples python examples/run_all.py`:

| # | Autopsy Script | Pathology Examined | Key Measured Finding (Synthetic Reproducible Run) |
|---|---|---|---|
| **01** | [`01_hft_taker_trap.py`](examples/01_hft_taker_trap.py) | Tick-level alpha vs VIP0 Taker + spread + latency | Positive gross IC (`+0.0449`) makes **`+610.9 bps`** on zero-cost paper, drops to **`-334.9 bps`** naive asymmetric Maker, **`-749.9 bps`** symmetric Maker, and **`-2098.0 bps`** (`7.5%` win rate) as VIP0 Taker |
| **02** | [`02_lookahead_and_delist_audit.py`](examples/02_lookahead_and_delist_audit.py) | Lookahead, delist drops, Bates double-counting, empty-edge noise | Dropping delisted `-92%` bar inflates terminal wealth (`0.5535` vs honest `0.3341`); naive Bates variance is **20.9× larger** than jump-stripped diffusive variance (`0.002838` vs `0.000136`); bare selector fails negative control (**47.5% FPR** on white noise) |
| **03** | [`03_high_ic_turnover_breakeven.py`](examples/03_high_ic_turnover_breakeven.py) | High-IC fast signal vs slow trend across friction sweep | Fast (`IC +0.0839`, turn `1.63`) wins at `0 bps` (`+9.51` vs `+8.75`), flips negative (`-1.04`) by **`8 bps`** friction while slow (`IC +0.0624`, turn `0.94`) stays positive (`+2.57`) |
| **04** | [`04_double_vol_norm_paradox.py`](examples/04_double_vol_norm_paradox.py) | Unfloored Inverse-Vol on a near-flat leg vs Equal `1/K` | Equal `1/K` delivers **`+1.527`** net Sharpe vs unfloored `InvVol` collapsing to **`+0.452`** by dumping **`52.7%`** weight into the noisy near-flat leg |
| **05** | [`05_blind_funding_squeeze_trap.py`](examples/05_blind_funding_squeeze_trap.py) | Blindly shorting extreme negative funding vs trend confirmation | Blind carry shorts wipe out (`-100.0%`, worst bar `-30.76%`, `DSR=0.0`) vs trend-confirmed carry shorts (`worst bar -8.76%`, `DSR=1.0`, Paired DM `t=12.612, p≈0`) |
| **06** | [`06_rough_path_shock_detection.py`](examples/06_rough_path_shock_detection.py) | Asynchronous 2nd-order Lévy Area + Stiefel shock detector | Passes **3/3** stylized facts (`kurt=16.68`, `lev=-0.233`); causal Rough-Path detector reaches **`92.7%`** cascade recall at **`1.78%`** calm false-alarm rate (`peak z=19.1`) |
| **07** | [`07_ephemeral_correlation_noise.py`](examples/07_ephemeral_correlation_noise.py) | Ephemeral lead-lag noise & "Correlation Compass" exclusion/hedging | Spurious lead-lag (`IS +0.0426 -> OOS -0.0829`) drags ranker OOS Sharpe from **`+2.546`** down to **`-10.664`** (`DM t=+6.461`); pruning correlated leaders cuts Sharpe (`+1.006 -> +0.776`) and correlation-hedging shorts drops it to `+0.793` |
| **08** | [`08_destructive_horizon_soup.py`](examples/08_destructive_horizon_soup.py) | Monolithic additive horizon soup vs orthogonal signal sleeves | During dips, slow pullback and fast flow negatively correlate (`-0.4849`): slow-only gets **`+1.768`** Sharpe, monolithic additive blending drops to **`-0.924`**, flow-vetoed pullback hits **`-1.487`**, while orthogonal sleeves achieve **`+4.457`** (`DM p=0.000554`) |
| **09** | [`09_early_breakeven_and_pyramid_trap.py`](examples/09_early_breakeven_and_pyramid_trap.py) | Early breakeven free-roll choke, tight TP caps & convex pyramiding | Baseline wide tail delivers **`+69.4%`** (`MaxDD -39.1%`, `SR +0.452`); early `+0.5%` breakeven choke drops to **`+20.4%`** (`MaxDD -42.6%`); tight TP caps at **`+6.6%`**; `2x` pyramiding near overextension spikes MaxDD to **`-72.0%`** |
| **10** | [`10_waterfall_short_and_sigmoid_deadzone.py`](examples/10_waterfall_short_and_sigmoid_deadzone.py) | Blind waterfall cascade shorts & uncalibrated sigmoid dead-zone | Chasing 3-bar waterfalls short yields **`30.6%`** win rate and **`-74.35%`** net return; unnormalized `w^T f` + `mean(r)` reward locks gate sigmoid inside **`[0.374, 0.523]`** and suppresses **`96.8%`** of bars `< 1.0x` (mean `0.928x`) vs causal z-score **`[0.028, 0.960]`** |

---

## 📦 Toolkit Architecture (`src/quant_autopsy/`)

| Module | What It Provides |
|---|---|
| [`validation.py`](src/quant_autopsy/validation.py) | `causal_expanding_median`, `check_temporal_truncation`, `survivorship_mtm_step`, `filter_finite_scores`, `probabilistic_sharpe_ratio`, `deflated_sharpe_ratio`, `paired_dm_test`, `negative_control_gate`, `benjamini_hochberg_fdr` |
| [`calibration.py`](src/quant_autopsy/calibration.py) | `crps_empirical`, `empirical_interval_coverage`, `stylized_facts_audit` (kurtosis, vol clustering, leverage effect), `bates_jump_stripped_variance`, `projected_ascent_with_feasibility`, `uncalibrated_kelly_fraction` |
| [`court.py`](src/quant_autopsy/court.py) | `ExecutionCourt`, `ExecutionConfig` (VIP0 Taker/Maker, spread, latency, `symmetric_exit_shield`), `friction_breakeven_sweep` |
| [`allocation.py`](src/quant_autopsy/allocation.py) | `cross_sectional_zscore` (sentinel `NaN`-safe), `inverse_vol_weights` (capped simplex + `min_vol_floor`), pure-NumPy `spinu_erc_weights`, `qlike_eigen_shrink_cov`, `apply_no_trade_band`, `portfolio_turnover` |
| [`shock_detector.py`](src/quant_autopsy/shock_detector.py) | Pure-NumPy 2nd-order exponential path signature + antisymmetric **Lévy Area** + **Stiefel orthogonal residual** `RoughShockDetector` |
| [`simulator.py`](src/quant_autopsy/simulator.py) | Deterministic synthetic market generators (microstructure ticks, cross-sectional delist panel, funding short squeezes, CAS-style flash-crash cascades) |

---

## 📖 Field Notes: The 22 Silent Traps

Read the full curated post-mortem handbook:
- 🇬🇧 **[22 Silent Traps Before Risking $1 (English)](docs/QUANT_LESSONS_EN.md)**
- 🇹🇷 **[1 Dolar Riske Atmadan Önceki 22 Sessiz Tuzak (Türkçe)](docs/QUANT_LESSONS_TR.md)**

Highlights covered in code & docs:
1. **Charting ≠ Approving Capital** — draw fans freely, deploy `0.0` capital unless OOS empirical coverage & proper CRPS pass.
2. **Negative Control Discipline** — if your selector promotes rules on white noise (`FPR = 47.5%`), it is overfitting shrinkage/ESS drop.
3. **Jump Variance Double-Counting** — computing $\theta = \mathrm{mean}(r^2)$ *and* adding discrete jumps injects tail variance twice.
4. **Silent `-inf` Optimizer Fallback to `1/N`** — constrained gradient ascent starting infeasible fails `-inf > -inf` and quietly returns naive `1/N`.
5. **Double Vol-Normalization & Flat-Book Traps** — variance measures inactivity, not risk, on quiet/carry legs.
6. **Non-Additive Timescales** — mixing negative dip flow with slow pullbacks cancels both edges; isolate incompatible half-lives orthogonally.
7. **Correlation as Risk Brake, Not Alpha Compass** — pruning correlated sector leaders swaps winners for flat laggards.
8. **Uncalibrated Gate Dead-Zones** — normalize logits with causal rolling z-scores and avoid subtracting raw `mean(r)` on right-skewed returns.

---

## ⚡ Quickstart

```bash
git clone https://github.com/7mertyavuz/quant-autopsy.git
cd quant-autopsy
pip install -e ".[dev]"

# Run the full test suite (26 unit + smoke tests)
pytest tests/ -ra

# Run all 10 reproducible failure autopsies
PYTHONPATH=src:examples python examples/run_all.py

# Or inspect any individual autopsy
PYTHONPATH=src python examples/01_hft_taker_trap.py
PYTHONPATH=src python examples/06_rough_path_shock_detection.py
```

---

## 🤝 Contributing & License

Pull requests adding new reproducible negative-result case studies (regime shifts, option skew illusions, borrow-fee asymmetry, slippage waterfalls) or improved causal statistical gates are welcome. All examples must run standalone on deterministic synthetic or clearly licensed data.

Licensed under the **MIT License** — see [LICENSE](LICENSE).
