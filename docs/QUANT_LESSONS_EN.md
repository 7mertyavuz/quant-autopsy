# Field Notes: 22 Silent Traps Before Risking $1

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

---

## Category E — Multi-Horizon, Correlation & Exit Traps

### 13. Ephemeral Lead-Lag Noise Flooding Rankers
High-frequency cross-asset lead-lag pairs with small in-sample correlations (`|r| ~ 0.01–0.04`) and near-zero out-of-sample persistence poison linear or tree rankers when injected as features (`07_ephemeral_correlation_noise.py`). They dilute genuine structural predictors, increase rank churn, and flip out-of-sample Sharpe negative.

### 14. The "Correlation Compass" Exclusion & Hedging Fallacy
Forcing top-rank selection to deduplicate correlated leaders (`rho >= 0.50`) or biasing the short leg toward positive correlation with long holdings looks prudent in covariance textbooks, yet backfires during real sector rotations: genuine sector winners *must* co-move, so pruning them swaps leaders for flat laggards (`07_ephemeral_correlation_noise.py`). **Rule:** Use correlation as a tail-risk circuit breaker, not as a substitute for cross-sectional alpha selection.

### 15. The Monolithic Multi-Horizon "Soup" & Flow-Pullback Cancellation
Additively blending fast order-flow imbalance and slower structural pullback signals into a single score causes **destructive interference** (`08_destructive_horizon_soup.py`). A healthy pullback inside an uptrend inherently exhibits negative short-term flow at the dip entry; subtracting negative flow cancels valid pullbacks and injects sub-threshold churn. Keep incompatible half-lives in **orthogonal non-interfering sleeves**.

### 16. Early Breakeven Free-Roll Choke & Convex Pyramiding Near Mean-Reversion Peaks
Tightening stops to `+0.5%` early ("never let a winner turn red") or capping take-profits aggressively chokes normal mid-trade retracements on right-tail winners without reducing portfolio MaxDD (`09_early_breakeven_and_pyramid_trap.py`). Conversely, pyramiding `2x` notional into already-extended swings places peak exposure directly ahead of mean-reversion peaks, sharply amplifying drawdown.

### 17. Chasing Waterfall Cascades & The Uncalibrated Sigmoid Dead-Zone
Blindly shorting severe multi-bar liquidation waterfalls hits violent V-shaped short-covering squeezes (`~31%` win rate, negative net expectancy in `10_waterfall_short_and_sigmoid_deadzone.py`). Separately, feeding small unnormalized online dot products `w^T f` into a fixed sigmoid locks adaptive gates inside `[0.37, 0.52]` ("dead-zone"), while centering rewards around `mean(r)` on right-skewed trade payoffs makes most updates negative and systematically under-sizes positions below `1.0x`. Use causal rolling logit z-scores and zero-centered bounded reward transforms.

---

## Category F — Multiple-Testing, Regime Complexity & Live Execution Traps

### 18. Narrow-Pool DSR Illusion & Complexity Creep Without Fresh OOS Proof
Computing the Deflated Sharpe Ratio (DSR) using the Sharpe standard deviation ($\sigma_{\text{SR}}$) of only a narrow single-script cluster of similar candidates artificially compresses dispersion and inflates DSR to `1.00`. Pooling across the full cumulative trial history exposes true statistical fragility (e.g., falling below the `0.95` institutional bar). Likewise, re-enabling complex or high-leverage legacy modules solely for historical in-sample Sharpe lift when they contribute `0.00 pp` on fresh out-of-sample data is pure selection bias; keep unverified modules in **shadow mode** without live order authority.

### 19. Bit-Exact Replay Parity ≠ Market Realism & Testnet Markout Illusion
`$0.000000` live-vs-replay parity, hundreds of passing unit tests, and zero-drop WebSocket uptime prove **software determinism**, not positive expected financial return. Similarly, positive passive (`GTX`) markout measured on thin, artificial Testnet/Demo order books (`25–150+ bp` spreads) does not represent Mainnet adverse selection; true execution edge and markout can only be measured on Mainnet over statistically meaningful fill counts.

### 20. Low-Beta Slot Concentration in Unconstrained Beta-Neutral Weighting
Equalizing Long/Short market beta via inverse-beta ($1/\beta_i$) weights without box constraints causes ultra-low-beta instruments (e.g., tokenized gold or near-stable assets) to absorb `50%+` of a leg's notional allocation, silently turning a diversified cross-sectional basket into a concentrated single-asset bet.

### 21. Asymmetric `MIN_NOTIONAL` Skew & Naive `ISOLATED` Margin in Paired L/S Baskets
When asymmetric regime scaling (e.g., bear-market `0.50x` Long / `1.00x` Short) is paired with small pilot capital, silently skipping orders below exchange `MIN_NOTIONAL` drops high-threshold Long legs while Shorts execute — introducing unintended heavy directional skew. Conversely, switching paired market-neutral L/S baskets blindly to `ISOLATED` margin prevents profitable legs from offsetting losing legs during violent spikes, causing premature single-leg liquidations. Prefer `CROSSED` margin inside a dedicated isolated sub-account combined with centralized gross/net exposure caps and exchange ADL quantile monitoring.

### 22. Unconfirmed-Cancel Double-Fills, Abandoned Legs & Throttled Liquidation Feeds
In paired Long/Short execution, abandoning an unfilled passive Maker leg turns a market-neutral basket into a directional beta bet, while submitting a fallback `IOC` order before exchange confirmation of `GTX` cancellation creates double-fill risk. Filter illiquid candidates upfront via a pre-trade L2 spread/depth gate, execute `GTX → confirmed cancel → price-capped IOC`, and shrink the unmatched opposing leg if a basket still cannot complete. Finally, public exchange liquidation WebSockets are rate-limited (e.g., single largest event per symbol per second) and do not represent total liquidation volume — use them first as cascade cooldown shields for passive entries rather than standalone alpha.
