"""Таблицы сравнения § 3.16 (по одной на систему) из results/baselines/*.json -> report.md (по-английски, как просил автор)."""
from __future__ import annotations
import json
from pathlib import Path

KNOB = {"pot": "p", "quantile": "p", "mad": "k", "cusum": "h"}
NAMES = {"pot": "POT/GPD", "quantile": "Empirical quantile", "mad": "Median + k·MAD", "cusum": "One-sided CUSUM"}


def f(x, nd=3):
    if x is None:
        return "—"
    if isinstance(x, float):
        if x != 0 and (abs(x) < 1e-3 or abs(x) >= 1e5):
            return f"{x:.2e}"
        return f"{x:.{nd}f}".rstrip("0").rstrip(".") if nd else f"{x:.0f}"
    return str(x)


def ci(d, nd=2):
    return f"{f(d['rate'], nd)} [{f(d['ci95'][0], nd)}, {f(d['ci95'][1], nd)}]"


def flag(s):
    return (f"median relative threshold difference {s['median_rel_threshold_diff']:.4f}; identical held-out alarms: "
            f"{'yes' if s['identical_test_alarms'] else 'no'} → **{'effectively the same cutoff' if s['effectively_same'] else 'different cutoffs'}**")


def budget_lines(b):
    s = (f"Budget: target {f(b['target_rate'], 4)} {b['unit']}; calibration exposure {f(b['calibration_exposure'], 1)}; "
         f"allowed calibration alarms = {b['allowed_calibration_alarms']}")
    if not b["target_resolvable"]:
        s += f". **Target not resolvable** ({b['note']}); effective budget {f(b['effective_rate'], 4)} {b['unit']}."
    return s


def brain(R):
    if R.get("status") != "ok":
        return f"## Stereo-EEG\n\nNot run: {R.get('detail')}\n"
    ref, ex = R["reference"], R["exposure_h"]
    L = ["## Stereo-EEG (sEEG-HFOs-8, one recording, one seizure)", "",
         f"Reference (published blind POT, {ref['published_spec']}, background 0–3600 s): threshold {f(ref['thr'])}, ξ = {f(ref['xi'])}, "
         f"alarm runs starting at {ref['episodes_run_start']} s; delay from run start {f(ref['dt_run_start_s'])} s, "
         f"from emission (3rd exceedance, end of window) {f(ref['dt_emission_s'])} s; published false alarms/h "
         f"{f(ref['false_alarms_per_hour_published'])}. Matches `reference_results`: **{ref['matches_reference_results']}**.", "",
         f"Exposure: background {f(ex['background'])} h (score and thresholds), calibration {f(ex['calibration'])} h, "
         f"held-out normal {f(ex['test_normal'])} h (7200 s to onset − 300 s). Independent events: **1**.", "", budget_lines(R["budget"]), ""]
    for mode, title in [("calibrated", "Calibrated to the budget (primary)"), ("nominal", "Nominal published level, no calibration (secondary)")]:
        L += [f"**{title}**", "",
              "| Detector | Setting | Threshold | Calibration FA/h [95% CI] | Held-out FA/h [95% CI] (n) | Early alarms | Seizure detected | Delay from emission, s |",
              "|---|---|---|---|---|---|---|---|"]
        for d, x in R[mode].items():
            st = f"{x.get('knob_name') or KNOB[d]} = {f(x['knob'], 4)}" + ("" if x.get("budget_attainable", True) else " (budget unattainable)")
            L.append(f"| {NAMES[d]} | {st} | {f(x['threshold'])} | {ci(x['cal_fa'])} | {ci(x['test_fa'])} ({x['test_fa']['n']}) | "
                     f"{len(x['early_alarm_episodes'])} | {'yes' if x['detected'] else 'no'} | {f(x['delay_s'], 1)} |")
        L.append("")
    L += [f"Quantile vs MAD (calibrated): {flag(R['same_cutoff'])}.", "",
          f"POT vs quantile (calibrated): {flag(R['same_cutoff_pot_quantile'])}.", ""]
    return "\n".join(L)


def aviation(R):
    ref = R["reference"]
    L = ["## NASA C-MAPSS FD001 (100 run-to-failure engines)", "",
         f"Reference (published, background 60 cycles): detected {ref['detected']}, median lead from run start {ref['lead_median_run_start']}; "
         f"healthy-check false-alarm engines (thresholds on cycles 1–30, alarms 31–60) {ref['false_alarm_engines_healthy_31_60_by_r']}. "
         f"Matches `reference_results`: **{ref['matches_reference_results']}**.", "",
         "Protocol: engine-level 2-fold cross-fitting (calibrate on 50 engines, freeze, test on the other 50; then swap), so every engine is "
         "held out once and no engine is in both roles. Per engine: score and thresholds from cycles 1–30, false alarms in 31–60, lead time "
         "to failure from the first alarm emitted at cycle ≥ 61. Healthy exposure: 1500 cycles per calibration half, 3000 held-out.", "",
         budget_lines(R["budget"]), ""]
    for mode, title in [("calibrated", "Calibrated to the budget (primary; pooled held-out engines)"), ("nominal", "Nominal published level, no calibration (secondary; all 100 engines)")]:
        L += [f"**{title}**", "",
              "| Detector | Setting | Median threshold | Held-out FA per 1000 healthy cycles [95% CI] (n; engines) | Missed [95% CI] | Early (RUL > 125) | Median lead, cycles [95% CI] | Lead IQR |",
              "|---|---|---|---|---|---|---|---|"]
        for d, x in R[mode].items():
            if mode == "calibrated":
                st = "; ".join(f"{k.split('_')[1]}: {f(v['knob'], 4)} (cal {v['cal_alarms']}{'' if v['budget_attainable'] else ', unattainable'})"
                               for k, v in ((k, R['folds'][k][d]) for k in R["folds"]))
            else:
                st = f"{KNOB[d]} = {f(x['knob'], 4)}"
            L.append(f"| {NAMES[d]} | {st} | {f(x['threshold_median'])} | {ci(x['test_fa'])} ({x['test_fa']['n']}; {x['engines_with_fa']}) | "
                     f"{x['missed']}/{x['n_test_engines']} [{f(x['missed_ci95'][0], 3)}, {f(x['missed_ci95'][1], 3)}] | {x['early_alarms']} | "
                     f"{f(x['lead_median'], 1)} [{f(x['lead_median_ci95'][0], 1)}, {f(x['lead_median_ci95'][1], 1)}] | {x['lead_iqr']} |")
        L.append("")
    if R.get("posthoc_fallback"):
        L += ["**Post-hoc sensitivity (added after seeing the primary result)**: for detectors whose budget was unattainable, the setting with "
              "the fewest calibration alarms (most sensitive among ties) instead of the most conservative grid point", "",
              "| Detector | Setting | Held-out FA per 1000 healthy cycles [95% CI] (n) | Missed | Early | Median lead [95% CI] |", "|---|---|---|---|---|---|"]
        for d, x in R["posthoc_fallback"].items():
            st = "; ".join(f"{k.split('_')[1]}: {f(R['folds'][k][d]['posthoc_fallback']['knob'], 4)} (cal {R['folds'][k][d]['posthoc_fallback']['cal_alarms']})" for k in R["folds"])
            L.append(f"| {NAMES[d]} | {st} | {ci(x['test_fa'])} ({x['test_fa']['n']}) | {x['missed']}/{x['n_test_engines']} | {x['early_alarms']} | "
                     f"{f(x['lead_median'], 1)} [{f(x['lead_median_ci95'][0], 1)}, {f(x['lead_median_ci95'][1], 1)}] |")
        L.append("")
    L += ["**POT minus baseline, same held-out engines (engine bootstrap, 2000 resamples)**", "",
          "| Baseline | Δ median lead, cycles [95% CI] | Δ false alarms (count) [95% CI] |", "|---|---|---|"]
    for d, x in R["paired_pot_minus_baseline"].items():
        L.append(f"| {NAMES[d]} | {f(x['lead_median_diff'], 1)} [{f(x['lead_median_diff_ci95'][0], 1)}, {f(x['lead_median_diff_ci95'][1], 1)}] | "
                 f"{x['fa_diff']} [{f(x['fa_diff_ci95'][0], 0)}, {f(x['fa_diff_ci95'][1], 0)}] |")
    L += ["", "**Operating curve (descriptive, all 100 engines; uses held-out data, so these are not valid operating points)**: "
          "median lead (missed) at the most sensitive setting whose healthy false-alarm rate is at most the level", "",
          "| Detector | " + " | ".join(f"FA ≤ {k.split('<=')[1]}/1000" for k in R["operating_curve"]["pot"]) + " |",
          "|---|" + "---|" * len(R["operating_curve"]["pot"])]
    for d, x in R["operating_curve"].items():
        L.append(f"| {NAMES[d]} | " + " | ".join("—" if v is None else f"{f(v['lead_median'], 1)} ({v['missed']})" for v in x.values()) + " |")
    g = R.get("diagnostics")
    if g:
        L += ["", f"Diagnostics: GPD shape ξ < 0 (bounded tail, finite endpoint) on {g['gpd_xi_negative_engines']} of {R['n_engines']} engines "
                  f"(median ξ = {g['gpd_xi_median']:.2f}, {g['gpd_n_excesses']} excesses per engine); share of healthy cycles 31–60 above the "
                  f"engine's background maximum: {100 * g['healthy_cycles_above_background_max']:.1f} %."]
    L += ["", f"Quantile vs MAD (calibrated, per-engine thresholds): {flag(R['same_cutoff'])}.", ""]
    return "\n".join(L)


def finance(R):
    ref, p = R["reference"], R["periods"]
    L = ["## S&P 500 (470 stocks, daily market loss)", "",
         f"Reference (published POT {ref['published_spec']}, background {ref['baseline_period']}): threshold {f(ref['thr_pot'], 5)}, ξ = {f(ref['xi_pot'])}, "
         f"{len(ref['extreme_days'])} extreme days in {ref['n_test_days']} test days {ref['extreme_days']}; clusters by gap "
         f"{ {k: v['clusters'] for k, v in ref['declustered'].items()} }. Matches `reference_results`: **{ref['matches_reference_results']}**.", "",
         f"Periods: background {p['background']}, calibration {p['calibration']}, held-out {p['test']}. "
         "**No independently defined event dates are available**, so no detection, delay or miss metrics are reported: only held-out alarms "
         "and how they cluster.", "", budget_lines(R["budget"]), ""]
    gaps = list(next(iter(R["calibrated"].values()))["clusters"])
    for mode, title in [("calibrated", "Calibrated to the budget (primary)"), ("nominal", "Nominal published level, no calibration (secondary)")]:
        L += [f"**{title}**", "",
              "| Detector | Setting | Threshold | Calibration alarms (250 d) | Held-out alarms per 250 d [95% CI] (n) | Episodes after clustering (" + ", ".join(g.replace('gap_', '≤') for g in gaps) + " d) | Overlap with published extreme days |",
              "|---|---|---|---|---|---|---|"]
        for d, x in R[mode].items():
            st = f"{x.get('knob_name') or KNOB[d]} = {f(x['knob'], 4)}" + ("" if x.get("budget_attainable", True) else " (budget unattainable)")
            a = x["test_alarms"]; r250 = {"rate": a["rate"] * 250, "ci95": [c * 250 for c in a["ci95"]]}
            L.append(f"| {NAMES[d]} | {st} | {f(x['threshold'], 5)} | {x['cal_alarms_rate']['n']} | {ci(r250)} ({a['n']}) | "
                     f"{', '.join(str(x['clusters'][g]) for g in gaps)} | {x['overlap_with_published_extreme_days']} |")
        L.append("")
    L += [f"Quantile vs MAD (calibrated): {flag(R['same_cutoff'])}.", "", f"POT vs quantile (calibrated): {flag(R['same_cutoff_pot_quantile'])}.", ""]
    L += ["Held-out alarm dates (calibrated):", ""] + [f"- {NAMES[d]}: {', '.join(x['alarm_dates']) or '—'}" for d, x in R["calibrated"].items()] + [""]
    return "\n".join(L)


def write(out):
    out = Path(out); parts = ["# § 3.16 baseline comparison: POT/GPD vs empirical quantile, median + MAD and CUSUM", "",
                              "Generated by `src/baseline_comparison.py`; protocol fixed in `protocol.json` before scoring.", ""]
    for name, fn in [("brain", brain), ("aviation", aviation), ("finance", finance)]:
        p = out / f"{name}.json"
        if p.exists():
            parts.append(fn(json.load(open(p))))
    (out / "report.md").write_text("\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    import sys
    write(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results" / "baselines")
