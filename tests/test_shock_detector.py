from __future__ import annotations

import numpy as np

from quant_autopsy.shock_detector import RoughShockConfig, RoughShockDetector
from quant_autopsy.simulator import generate_flash_crash_stream


def test_rough_shock_detector_flags_liquidation_cascade_causally() -> None:
    stream = generate_flash_crash_stream(n_events=800, crash_start=380, crash_end=430, seed=101)
    feats = np.column_stack([np.log(stream.prices / stream.prices[0]), np.cumsum(stream.signed_volumes) / 250.0])

    det = RoughShockDetector(
        n_channels=2,
        config=RoughShockConfig(gamma=0.25, levy_weight=1.5, baseline_window=120, z_threshold=2.8, warm_min=60),
    )
    sig = det.detect_stream(feats, stream.timestamps)

    crash_recall = float(np.mean(sig.is_shock[stream.is_shock_regime]))
    calm_mask = (~stream.is_shock_regime) & (np.arange(len(stream.prices)) >= 60)
    calm_fpr = float(np.mean(sig.is_shock[calm_mask]))

    assert crash_recall > 0.70
    assert calm_fpr < 0.08
    # Early warmup rows must never fire alerts
    assert not np.any(sig.is_shock[:60])
