from __future__ import annotations

import importlib
import sys
from pathlib import Path

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def test_all_autopsy_examples_execute_cleanly() -> None:
    if str(EXAMPLES_DIR) not in sys.path:
        sys.path.insert(0, str(EXAMPLES_DIR))

    for name in [
        "01_hft_taker_trap",
        "02_lookahead_and_delist_audit",
        "03_high_ic_turnover_breakeven",
        "04_double_vol_norm_paradox",
        "05_blind_funding_squeeze_trap",
        "06_rough_path_shock_detection",
    ]:
        mod = importlib.import_module(name)
        res = mod.run()
        assert isinstance(res, dict) and len(res) > 0
