"""Run all six reproducible quantitative autopsies and print an executive summary."""
from __future__ import annotations

import importlib


MODULES = [
    "01_hft_taker_trap",
    "02_lookahead_and_delist_audit",
    "03_high_ic_turnover_breakeven",
    "04_double_vol_norm_paradox",
    "05_blind_funding_squeeze_trap",
    "06_rough_path_shock_detection",
]


def main() -> None:
    print("====================================================================")
    print("  QUANT-AUTOPSY: Reproducible Failure Forensics Suite")
    print("====================================================================\n")
    for mod_name in MODULES:
        mod = importlib.import_module(mod_name)
        res = mod.run()
        print(f"[{mod_name}]")
        if mod_name == "01_hft_taker_trap":
            print(
                f"  Gross IC={res['gross_ic']:+.4f} | "
                f"Paper={res['regimes']['optimistic_paper']['net_bps']:+.1f} bps vs "
                f"VIP0 Taker={res['regimes']['realistic_vip0_taker']['net_bps']:+.1f} bps"
            )
        elif mod_name == "02_lookahead_and_delist_audit":
            print(
                f"  Naive Delist Wealth={res['survivorship_naive_terminal_wealth']:.4f} vs "
                f"Honest={res['survivorship_honest_terminal_wealth']:.4f} | "
                f"Bates Var Naive={res['bates_naive_var']} vs Jump-Stripped={res['bates_jump_stripped_var']} | "
                f"NegControl FPR={res['bare_selector_false_positive_rate']}"
            )
        elif mod_name == "03_high_ic_turnover_breakeven":
            f0, f12 = res["fast"][0], res["fast"][3]
            s12 = res["slow"][3]
            print(
                f"  IC Fast={res['fast_ic']:+.4f} vs Slow={res['slow_ic']:+.4f} | "
                f"0 bps Fast Sharpe={f0['sharpe']:+.2f} -> 12 bps Fast={f12['sharpe']:+.2f} vs Slow={s12['sharpe']:+.2f}"
            )
        elif mod_name == "04_double_vol_norm_paradox":
            eq = res["equal_1_over_K"]
            raw = res["unfloored_inv_vol"]
            print(
                f"  Equal 1/K NetSharpe={eq['net_sharpe']:+.3f} (MaxW={eq['avg_max_weight']}) vs "
                f"Unfloored InvVol={raw['net_sharpe']:+.3f} (FlatLegW={raw['leg0_avg_weight']}, Turn={raw['avg_turnover']})"
            )
        elif mod_name == "05_blind_funding_squeeze_trap":
            print(
                f"  Blind Cum={res['naive']['cum_pct']:+.2f}% (WorstBar={res['naive']['worst_bar_pct']:+.2f}%) vs "
                f"Confirmed Cum={res['confirmed']['cum_pct']:+.2f}% | DM p={res['dm_p_value']}"
            )
        elif mod_name == "06_rough_path_shock_detection":
            print(
                f"  StylizedFacts={res['stylized_facts_score']} | "
                f"CrashRecall={res['crash_recall_pct']}% (CalmFPR={res['calm_false_positive_pct']}%) | "
                f"OverconfGate={res['overconfident_capital_mult']} vs Calibrated={res['calibrated_capital_mult']}"
            )
        print()


if __name__ == "__main__":
    main()
