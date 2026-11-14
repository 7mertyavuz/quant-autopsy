# Field Notes: 12 Silent Traps Before Risking $1

> Distilled from real post-mortems across probabilistic forecasting systems, multi-agent Complex Adaptive System (CAS) market simulations, and multi-asset execution audits.

---

## Category A — Statistical & Calibration Traps

### 1. Charting Is Not Approving Capital
A forecast engine can always render a fan chart or probability density for visual inspection. **Rendering an estimate does not earn capital allocation.** Unless empirical interval coverage (e.g., 50% band capturing ~50% out-of-sample outcomes within tolerance) and proper scoring (**CRPS**) pass on holdout slices, deployment multiplier must stay **0.0**.

### 2. Missing Negative Controls (Promoting Pure Noise)
When reweighting ensemble paths or tuning gating parameters $\lambda$, sharper distributions drop effective sample size (Kish ESS) and can lower mean CRPS or boost Sharpe purely by luck on zero-edge noise.
- **Fix:** Always run a paired Diebold-Mariano / HAC test against the simplest baseline *and* test the rule against an uninformative Gaussian negative control (`negative_control_gate`).

### 3. Compound Variance Double-Counting (The Bates Trap)
In jump-diffusion models, setting long-run diffusive variance $\theta = \mathrm{mean}(r^2)$ on raw returns that already contain discrete jumps means **jump variance is already inside $\theta$**. Adding explicit jump intensity $\lambda \mathbb{E}[J^2]$ injects jump variance *twice*, hollowing out the center of the predictive distribution.
- **Fix:** Screen jumps via local bipower variation (`bates_jump_stripped_variance`), replace outliers with local median magnitude (preserving series length & ACF), then calibrate diffusive parameters.

### 4. Uncalibrated Kelly / Confidence-Squared Leverage
The Kelly fraction $f^* = \frac{p(b+1)-1}{b}$ is optimal **only when $p$ is calibrated**. Applying full Kelly or $\text{conf}^2$ sizing to overconfident model probabilities multiplies estimation error with leverage and turns positive gross signals into geometric ruin.
- **Fix:** Gate sizing behind empirical calibration (`empirical_interval_coverage`), use fractional Kelly ($\le 0.25\times$), and enforce a hard leverage cap (`uncalibrated_kelly_fraction`).

---

## Category B — Lookahead, Data & Survivorship Traps

### 5. Full-Sample Normalization & Unshifted Medians
Computing a normalization scalar (`median`, `mean`, `std`, quantile rank) over the whole DataFrame before slicing train/test leaks future regime shifts backward into early trades (`causal_expanding_median` fixes this with strict `[:t]` slices).

### 6. Delisted Asset Evaporation (Survivorship Illusion)
Dropping delisted assets cleanly or masking their weight to `0.0` at the terminal bar erases real tail losses (`-80%` to `-100%`) — especially on contrarian or dip-buying rules.
- **Fix:** `survivorship_mtm_step` charges realized terminal returns (or `-1.0` full write-off if return is missing) whenever non-zero capital was held entering the delist bar.

### 7. Naive Zeroing of Missing Scores (`NaN -> 0.0`)
Replacing masked/inactive assets with `0.0` *before* cross-sectional z-scoring pulls the cross-sectional mean toward zero and compresses standard deviation. Keep inactive assets as `NaN` throughout cross-sectional standardization (`cross_sectional_zscore(..., mask=...)`).

---

## Category C — Engineering & Contract Silences

### 8. Silent Infeasible Optimizer Fallback Returning `1/N`
In projected gradient ascent over constrained capacity (`max_gross` / order-book depth cliffs returning $-\infty$), starting from `w0 = 1/N` makes the acceptance check `new_obj > cur_obj` compare `-inf > -inf` (`False`). The loop breaks immediately and silently returns `w0` (`1/N` equal weight) labeled as an `"optimal"` portfolio!
- **Fix:** Explicitly backtrack initial gross scale until finite feasibility or return an explicit failure status (`projected_ascent_with_feasibility`).

### 9. Self-Canceling Missing Schema Fields (`getattr(..., 0.0)`)
When cross-repo data contracts drop a field (e.g., missing `mid` price), defensive code like `mid = microprice / (1 + getattr(book, "microprice_dev", 0.0)); dev = microprice / mid - 1` never crashes — it simplifies algebraically to `0.0` forever, disabling microstructure alpha silently.
- **Rule:** Never synthesize a contract input from its own default; validate schema presence explicitly and fail loudly or test with synthetic non-zero inputs.

### 10. Silent Drift Under Passing Unit Tests
Unit tests passing after adding experimental layers do not mean validated out-of-sample behavior was preserved. Every promoted model requires a deterministic **golden-output invariance test** (`check_temporal_truncation` + fixed-seed output lock) and opt-in flags for new components.

---

## Category D — Execution, Turnover & Allocation Traps

### 11. Microstructure IC vs Realizable Net Edge + Maker Exit Optimism
A signal with genuinely positive tick-level Information Coefficient can bleed consistently after VIP0 taker fees, half-spread crossing, and 1–2 tick transmission latency (`ExecutionCourt`). Worse, modeling stop-losses and horizon closes as zero-slippage Maker fills hides asymmetric tail costs (`symmetric_exit_shield=True` prevents this). Similarly, fast high-IC signals regularly lose net Sharpe to lower-IC structural trends once friction crosses breakeven (~4–10 bps in active cross-sections).

### 12. The Flat-Book & Double Vol-Normalization Paradox
Inverse-volatility weighting assumes variance equals risk. For a near-flat or low-variance book (e.g., slow carry), realized variance measures *inactivity*, causing unfloored `1/vol` to dump >50% of capital into the quietest book (`04_double_vol_norm_paradox.py`) while daily vol jitter bleeds turnover fees. Likewise, re-normalizing already volatility-scaled legs distorts intended risk budgets vs simple capped or equal `1/K` slices.
