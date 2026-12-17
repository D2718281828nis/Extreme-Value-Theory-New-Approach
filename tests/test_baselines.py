"""Примитивы сравнения § 3.16 (src/baseline_comparison.py): подгонка GPD, моменты тревог, CUSUM, склейка, настройка бюджета."""
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import common as C
import baseline_comparison as BC


@pytest.mark.parametrize("seed", range(4))
def test_pot_quantile_equals_common_pot_threshold(seed):
    x = np.random.default_rng(seed).gumbel(size=400)
    for u_q, g in [(0.8, 0.999), (0.9, 0.998), (0.8, 0.99)]:
        thr, xi = C.pot_threshold(x, u_q, g)
        fit = BC.gpd_fit(x, u_q)
        assert fit[1] == pytest.approx(xi) and BC.pot_quantile(fit, 1 - g) == pytest.approx(thr)


def loop_emissions(x, thr, r):
    out, run = [], 0
    for i, v in enumerate(x):
        run = run + 1 if v > thr else 0
        if run == r:
            out.append(i)
    return out


@pytest.mark.parametrize("seed", range(5))
def test_run_emissions_is_rth_exceedance(seed):
    x = np.random.default_rng(seed).normal(size=500)
    for r in [1, 2, 3]:
        assert BC.run_emissions(x, 0.8, r).tolist() == loop_emissions(x, 0.8, r)
    # момент подачи = начало серии из common.detect + (r − 1)
    bg = np.random.default_rng(seed + 100).normal(size=200)
    d = C.detect(np.r_[bg, x + 2], {"method": "pot", "u_q": 0.8, "gamma": 0.99, "r": 3}, 200)
    em = BC.run_emissions(x + 2, d["thr"], 3) + 200
    assert len(em) > 0
    assert em.tolist() == [a + 2 for a in d["alarms"]]


def test_cusum_resets_and_fires():
    z = np.r_[np.zeros(5), np.full(4, 2.0), np.zeros(5)]       # шаги S: 1.5, 3, 4.5, 6
    assert BC.cusum_emissions(z, 4.0).tolist() == [7]           # 4.5 ≥ 4 на 3-м шаге сдвига, затем сброс
    assert BC.cusum_emissions(z, 1.0).tolist() == [5, 6, 7, 8]
    assert BC.cusum_emissions(np.zeros(50), 0.1).tolist() == []


def test_episodes_chain():
    assert BC.episodes([1, 30, 70, 200, 250, 400], 60) == [1, 200, 400]
    assert BC.episodes([5, 6, 7], 0) == [5, 6, 7]
    assert BC.episodes([], 10) == []


def test_tune_picks_most_sensitive_feasible_and_flags_unattainable():
    order = BC.conservative_order("mad")
    counts = {k: [0, 1, 1, 2, 5][5 * i // len(order)] for i, k in enumerate(order)}
    t = BC.tune("mad", lambda k: counts[k], 1)
    assert t["budget_attainable"] and t["cal_alarms"] == 1
    assert counts[t["knob"]] == 1 and all(counts[k] <= 1 for k in BC.conservative_order("mad") if k >= t["knob"])
    u = BC.tune("quantile", lambda k: 3, 1)
    assert not u["budget_attainable"] and u["knob"] == 0.0          # самая консервативная точка — максимум фона


def test_budget_rule_resolution():
    b = BC.budget_rule({"budget": {"target": 0.2, "per": 3600.0, "label": "per h"}}, 3600.0)
    assert not b["target_resolvable"] and b["allowed_calibration_alarms"] == 1 and b["effective_rate"] == pytest.approx(1.0)
    b = BC.budget_rule({"budget": {"target": 1.0, "per": 1000.0, "label": "per 1000"}}, 1500.0)
    assert b["target_resolvable"] and b["allowed_calibration_alarms"] == 1


def test_poisson_ci_garwood():
    c = BC.poisson_ci(0, 1.0)
    assert c["ci95"][0] == 0 and c["ci95"][1] == pytest.approx(3.689, abs=1e-3)
    c = BC.poisson_ci(5, 2.0)
    assert c["rate"] == 2.5 and c["ci95"][0] == pytest.approx(1.6235 / 2, abs=1e-3)


def test_quantile_saturates_at_background_max():
    fit = BC.Fitted(np.arange(30.0), 0.8)
    assert fit.threshold("quantile", 0.0) == 29.0
    assert fit.threshold("mad", 0.0) == pytest.approx(14.5)
