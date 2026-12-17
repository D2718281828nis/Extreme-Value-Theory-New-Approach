"""§ 3.16: сравнение порога POT/GPD с базовыми правилами при одинаковом бюджете ложных тревог (три системы главы 7).

Вопрос: улучшает ли порог POT/GPD обнаружение (задержку, пропуски) при сопоставимой частоте ложных тревог?

Детекторы (на одном и том же предобработанном индикаторе — том же, что в пайплайнах главы 7):
  pot      — порог POT/GPD (common.pot_threshold: GPD над квантилем u_q фона), ручка — хвостовая вероятность p = 1 − γ;
  quantile — эмпирический квантиль фона уровня 1 − p (p = 0 — максимум фона, дальше правило не продолжается);
  mad      — медиана + k · 1,4826 · MAD фона, ручка — k;
  cusum    — односторонняя CUSUM S_t = max(0, S_{t−1} + z_t − K), z = (x − медиана) / (1,4826 · MAD) фона, K = 0,5;
             тревога при S_t ≥ h, после тревоги S = 0; ручка — h.
У трёх пороговых детекторов одно правило тревоги — r превышений подряд (r из опубликованной конфигурации POT), так что
различается только оценка порога. Тревога подаётся в момент, когда правило выполнено (r-е превышение, пересечение h),
а не в начале серии, как в common.detect; после тревоги пороговый детектор снова взводится, только когда серия прервётся.

Протокол (PROTOCOL ниже) зафиксирован до расчёта и записывается в protocol.json до чтения данных:
  периоды фона / калибровки / проверки заданы в единицах времени, а не по известному началу события;
  ручка каждого детектора — самое чувствительное значение, при котором число тревог на нормальных калибровочных данных
  не больше allowed = floor(бюджет · экспозиция); значения перебираются от консервативного к чувствительному до первого
  нарушения. Если бюджет · экспозиция < 1, калибровка не различает целевую частоту и нуль: используется наименьшая
  разрешимая частота 1 / экспозиция (allowed = 1), это записывается. Если бюджет недостижим даже в самой консервативной
  точке (квантиль = максимум фона, порог POT = конечная точка GPD при ξ < 0), это тоже записывается;
  настройки замораживаются и лишь затем применяются к проверочным данным; фактическая частота ложных тревог —
  с точным интервалом Пуассона (Гарвуд).
Подсчёт тревог: ложные и ранние тревоги считаются эпизодами (тревоги, между которыми не больше D единиц, — один эпизод,
цепочкой, как episodes() в brain_seeg_pipeline); обнаружение — первая тревога в окне события, независимо от склейки.

Вторичный анализ (nominal): те же детекторы без калибровки, по номинальному уровню опубликованной конфигурации
(p = 1 − γ; для MAD k = Φ⁻¹(1 − p); для CUSUM h = 5) — здесь видно, что даёт экстраполяция GPD сама по себе.

Запуск из корня проекта:
    OMP_NUM_THREADS=1 .venv/bin/python src/baseline_comparison.py --out results/baselines
"""
from __future__ import annotations
import argparse, json, subprocess, sys, time, warnings
from math import floor
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import common as C

warnings.filterwarnings("ignore")
DETECTORS = ["pot", "quantile", "mad", "cusum"]
THRESHOLD_DETECTORS = ["pot", "quantile", "mad"]
CUSUM_K = 0.5
SAME_CUTOFF_REL = 0.01           # «фактически тот же порог»: медиана |thr_q − thr_mad| / max(...) < 1 %

PROTOCOL = {
    "brain": {
        "unit": "s", "score": "brain_seeg_pipeline.indicator: Mahalanobis (Ledoit–Wolf) of 1–67 Hz band log-power, fitted on background",
        "onset_s": 10396.445, "event_end_s": 10452,
        "background": [0, 3600], "calibration": [3600, 7200], "test": [7200, 10550],
        "r": 3, "u_q": 0.8, "refractory": 60,
        "event_window": "alarm emitted in [onset − 60 s, 10452 s] (published SEIZ window); delay = emission − onset",
        "early_zone": "alarm episodes starting in [onset − 300 s, onset − 60 s): early, neither FA nor detection",
        "normal_test": "[7200 s, onset − 300 s); alarms after 10452 s (postictal) are not counted",
        "budget": {"target": 0.2, "per": 3600.0, "label": "false alarms per hour"},
        "nominal": {"p": 0.001, "cusum_h": 5.0},
        "emission_time": "end of the 1-s window in which the rule completes: (i + 1) s"},
    "aviation": {
        "unit": "cycle", "score": "aviation_cmapss_pipeline.health_indicator(X, 30): Mahalanobis of 14 sensors fitted on cycles 1–30",
        "background_cycles": [1, 30], "healthy_cycles": [31, 60], "monitoring": "cycle 61 to failure",
        "r": 3, "u_q": 0.8, "refractory": 10,
        "split": "engines permuted with RandomState(2026), halves A/B; 2-fold cross-fitting (calibrate on A, test on B and vice versa)",
        "event": "failure = last cycle; detection = first alarm emitted at cycle ≥ 61; lead = life − emission cycle",
        "early": "first monitoring alarm with RUL at emission > 125 cycles (outside the conventional piecewise-linear degradation zone)",
        "false_alarm": "alarm episodes emitted in cycles 31–60 (assumed healthy; C-MAPSS has no degradation-onset labels)",
        "budget": {"target": 1.0, "per": 1000.0, "label": "false alarms per 1000 healthy engine-cycles"},
        "nominal": {"p": 0.001, "cusum_h": 5.0}, "bootstrap": 2000, "split_seed": 2026},
    "finance": {
        "unit": "trading day", "score": "market loss L_t = −mean log return of 470 stocks (finance_sp500_pipeline)",
        "background": [0, 250], "calibration": [250, 500], "test": [500, None],
        "r": 1, "u_q": 0.9, "refractory": 0, "cluster_gaps": [1, 5, 10, 20, 40],
        "events": "no independently defined event dates in the data: event-level metrics are not reported",
        "budget": {"target": 0.002, "per": 1.0, "label": "alarms per trading day"},
        "nominal": {"p": 0.002, "cusum_h": 5.0}},
}

# ------------------------------------------------------------------ детекторы
P_GRID = np.r_[np.geomspace(0.5, 1e-12, 400), 0.0]                     # хвостовая вероятность (pot, quantile), от чувствительного
K_GRID = np.r_[np.linspace(0, 5, 101), np.geomspace(5.05, 1e5, 500)]   # mad
H_GRID = np.r_[np.linspace(0.05, 5, 100), np.geomspace(5.05, 1e6, 500)]  # cusum


def gpd_fit(x, u_q):
    """Та же ML-подгонка GPD, что в common.pot_threshold (проверяется тестом); возвращает (u, xi, beta, pu)."""
    x = np.asarray(x, float); u = np.quantile(x, u_q); exc = x[x > u] - u
    best, best_nll = None, np.inf
    for st in [None, -0.2, 0.0, 0.2]:
        try:
            f = stats.genpareto.fit(exc, floc=0) if st is None else stats.genpareto.fit(exc, st, floc=0, scale=exc.mean())
            nll = stats.genpareto.nnlf(f, exc)
            if np.isfinite(nll) and nll < best_nll:
                best, best_nll = f, nll
        except Exception:
            pass
    return float(u), float(best[0]), float(best[2]), float((x > u).mean())


def pot_quantile(fit, p):
    """Порог POT при хвостовой вероятности p (= 1 − γ); p ≥ pu — ниже порога u, вне модели (nan); p = 0 — конечная точка."""
    u, xi, beta, pu = fit
    if p >= pu:
        return np.nan
    if p == 0:
        return u - beta / xi if xi < 0 else np.inf
    return float(u + stats.genpareto.ppf(1 - p / pu, xi, 0, beta))


def robust(base):
    med = float(np.median(base)); s = float(1.4826 * np.median(np.abs(base - med)))
    return med, s if s > 0 else float(np.std(base) or 1.0)


class Fitted:
    """Всё, что детекторы берут из фона одного ряда (одного двигателя)."""
    def __init__(self, base, u_q):
        self.base = np.asarray(base, float); self.gpd = gpd_fit(self.base, u_q); self.med, self.sig = robust(self.base)

    def threshold(self, det, knob):
        if det == "pot":
            return pot_quantile(self.gpd, knob)
        if det == "quantile":
            return float(np.quantile(self.base, 1 - knob))
        if det == "mad":
            return self.med + knob * self.sig
        raise ValueError(det)


def run_emissions(x, thr, r):
    """Индексы, в которых серия превышений x > thr впервые достигает длины r (момент подачи тревоги)."""
    m = np.asarray(x) > thr
    if not m.any():
        return np.array([], int)
    c = np.cumsum(m); last = np.maximum.accumulate(np.where(~m, c, 0))
    return np.flatnonzero((c - last) == r)


def cusum_emissions(z, h, K=CUSUM_K):
    S, out = 0.0, []
    for i, v in enumerate(z):
        S = S + v - K
        if S < 0: S = 0.0
        if S >= h:
            out.append(i); S = 0.0
    return np.array(out, int)


def emissions(fit, det, knob, x, r):
    """Тревоги детектора на отрезке x (состояние с нуля в начале отрезка); индексы относительно начала отрезка."""
    if det == "cusum":
        return cusum_emissions((np.asarray(x, float) - fit.med) / fit.sig, knob)
    thr = fit.threshold(det, knob)
    return np.array([], int) if not np.isfinite(thr) else run_emissions(x, thr, r)


def episodes(t, gap):
    """Начала эпизодов: тревоги, между которыми не больше gap, склеиваются цепочкой (как brain_seeg_pipeline.episodes)."""
    t = list(np.asarray(t, float)); out = []
    for i, v in enumerate(t):
        if i == 0 or v - t[i - 1] > gap:
            out.append(v)
    return out


def knob_grid(det):
    return {"pot": P_GRID, "quantile": P_GRID, "mad": K_GRID, "cusum": H_GRID}[det]


def conservative_order(det):
    """Значения ручки от самого консервативного к самому чувствительному (все сетки заданы от чувствительного)."""
    return knob_grid(det)[::-1]


def tune(det, count_fn, allowed):
    """Самое чувствительное значение ручки, при котором count_fn(knob) ≤ allowed, перебор от консервативного до первого
    нарушения. Значения, при которых порог не определён (POT ниже u), пропускаются."""
    chosen, n_chosen, first = None, None, None
    for k in conservative_order(det):
        n = count_fn(k)
        if n is None:
            continue
        if first is None:
            first = (float(k), int(n))
        if n <= allowed:
            chosen, n_chosen = float(k), int(n)
        else:
            break
    if chosen is None:  # недостижимо: берётся самая консервативная точка (правило протокола)
        return {"knob": first[0], "cal_alarms": first[1], "budget_attainable": False}
    return {"knob": chosen, "cal_alarms": n_chosen, "budget_attainable": True}


def tune_fallback_posthoc(det, count_fn):
    """ДОБАВЛЕНО ПОСЛЕ РАСЧЁТА (post hoc), только для недостижимого бюджета: наименьшее число тревог на калибровке по всей
    сетке, среди таких значений — самое чувствительное. Первичным остаётся правило tune; это анализ чувствительности."""
    best = None
    for k in conservative_order(det):
        n = count_fn(k)
        if n is not None and (best is None or n <= best[1]):
            best = (float(k), int(n))
    return {"knob": best[0], "cal_alarms": best[1], "budget_attainable": False, "post_hoc": True}


def budget_rule(spec, exposure):
    tgt = spec["budget"]["target"] / spec["budget"]["per"]       # тревог на единицу времени
    resolvable = tgt * exposure >= 1
    eff = tgt if resolvable else 1.0 / exposure
    return {"target_rate": tgt * spec["budget"]["per"], "unit": spec["budget"]["label"], "calibration_exposure": exposure,
            "target_resolvable": bool(resolvable), "effective_rate": eff * spec["budget"]["per"],
            "allowed_calibration_alarms": int(floor(eff * exposure + 1e-9)),
            "note": None if resolvable else "target × calibration exposure < 1: calibration cannot distinguish the target "
                                            "from zero; the smallest resolvable rate 1/exposure is used"}


def poisson_ci(n, exposure, per=1.0, alpha=0.05):
    lo = 0.0 if n == 0 else stats.chi2.ppf(alpha / 2, 2 * n) / 2
    hi = stats.chi2.ppf(1 - alpha / 2, 2 * n + 2) / 2
    return {"n": int(n), "exposure": float(exposure), "rate": per * n / exposure,
            "ci95": [per * lo / exposure, per * hi / exposure]}


def knob_label(det):
    return {"pot": "tail prob p = 1 − γ", "quantile": "tail prob p (quantile 1 − p)", "mad": "k (× 1.4826·MAD)",
            "cusum": f"h (K = {CUSUM_K})"}[det]


def nominal_knob(det, spec):
    p = spec["nominal"]["p"]
    return {"pot": p, "quantile": p, "mad": float(stats.norm.isf(p)), "cusum": spec["nominal"]["cusum_h"]}[det]


def git_head():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return None


# ------------------------------------------------------------------ 1. стерео-ЭЭГ
def run_brain(out):
    import paths as PA
    import brain_seeg_pipeline as Bp
    P = PROTOCOL["brain"]; path = PA.find_seeg_derived()
    if path is None:
        return {"status": "missing data", "detail": "sEEG-HFOs-8_cases_derived.npz not found (scripts/fetch_data.py --only seeg)"}
    d, names, _, _ = Bp.load(str(path))
    # опубликованная конфигурация (эталон): Bp.detection — та же функция, что в пайплайне
    pub, hi, *_ = Bp.detection(d)
    ref = json.load(open(ROOT / "reference_results/brain/results.json"))["detection"]
    on, r = P["onset_s"], P["r"]
    reference = {"published_spec": C.load_spec("brain")["blind_pot"],
                 "thr": pub["blind_pot"]["thr"], "xi": pub["blind_pot"]["xi"], "episodes_run_start": pub["blind_pot"]["episodes"],
                 "dt_run_start_s": pub["blind_pot"]["dt"],
                 "dt_emission_s": None if pub["blind_pot"]["dt"] is None else pub["blind_pot"]["dt"] + r,
                 "false_alarms_per_hour_published": pub["blind_pot"]["false_alarms_per_hour"],
                 "matches_reference_results": bool(np.isclose(pub["blind_pot"]["thr"], ref["blind_pot"]["thr"], rtol=1e-6)
                                                   and pub["blind_pot"]["episodes"] == ref["blind_pot"]["episodes"]),
                 "gev_reference": {"thr": pub["blind_gev"]["thr"], "episodes_run_start": pub["blind_gev"]["episodes"],
                                   "false_alarms_per_hour": pub["blind_gev"]["false_alarms_per_hour"]}}
    b0, b1 = P["background"]; c0, c1 = P["calibration"]; t0, t1 = P["test"]
    fit = Fitted(hi[b0:b1], P["u_q"])
    budget = budget_rule(P, float(c1 - c0))
    cal = hi[c0:c1]; test = hi[t0:t1]
    def cal_count(det, k):
        if det == "pot" and not np.isfinite(fit.threshold("pot", k)):
            return None
        e = emissions(fit, det, k, cal, r) + c0 + 1.0
        return len(episodes(e, P["refractory"]))
    ev_lo, ev_hi, early_lo = on - 60, P["event_end_s"], on - 300
    def evaluate(det, k):
        e = emissions(fit, det, k, test, r) + t0 + 1.0                # моменты подачи, с
        ev = [float(t) for t in e if ev_lo <= t <= ev_hi]
        eps = episodes(e, P["refractory"])
        fa = [t for t in eps if t < early_lo]; early = [t for t in eps if early_lo <= t < ev_lo]
        thr = None if det == "cusum" else fit.threshold(det, k)
        return {"threshold": thr, "alarm_times_s": [float(t) for t in e],
                "detected": bool(ev), "delay_s": None if not ev else ev[0] - on,
                "false_alarm_episodes": fa, "early_alarm_episodes": early,
                "test_fa": poisson_ci(len(fa), early_lo - t0, 3600.0)}
    rows, nominal = {}, {}
    for det in DETECTORS:
        tn = tune(det, lambda k: cal_count(det, k), budget["allowed_calibration_alarms"])
        rows[det] = {"knob_name": knob_label(det), **tn,
                     "cal_fa": poisson_ci(tn["cal_alarms"], c1 - c0, 3600.0), **evaluate(det, tn["knob"])}
        kn = nominal_knob(det, P)
        nominal[det] = {"knob": kn, "cal_fa": poisson_ci(cal_count(det, kn) or 0, c1 - c0, 3600.0), **evaluate(det, kn)}
    res = {"status": "ok", "data": str(path.name), "n_independent_events": 1, "n_recordings": 1,
           "reference": reference, "budget": budget,
           "exposure_h": {"background": (b1 - b0) / 3600, "calibration": (c1 - c0) / 3600, "test_normal": (early_lo - t0) / 3600},
           "calibrated": rows, "nominal": nominal,
           "same_cutoff": same_cutoff([rows["quantile"]["threshold"]], [rows["mad"]["threshold"]],
                                      rows["quantile"]["alarm_times_s"] == rows["mad"]["alarm_times_s"]),
           "same_cutoff_pot_quantile": same_cutoff([rows["pot"]["threshold"]], [rows["quantile"]["threshold"]],
                                                   rows["pot"]["alarm_times_s"] == rows["quantile"]["alarm_times_s"]),
           "cal_score_max": float(cal.max()), "background_score_max": float(hi[b0:b1].max())}
    return res


def same_cutoff(a, b, identical_alarms):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rel = np.abs(a - b) / np.maximum(np.abs(a), np.abs(b))
    med = float(np.nanmedian(rel))
    return {"median_rel_threshold_diff": med, "identical_test_alarms": bool(identical_alarms),
            "effectively_same": bool(med < SAME_CUTOFF_REL or identical_alarms)}


# ------------------------------------------------------------------ 2. C-MAPSS FD001
def run_aviation(out):
    import paths as PA
    import aviation_cmapss_pipeline as Av
    P = PROTOCOL["aviation"]; r, D = P["r"], P["refractory"]
    d1, _ = Av.load(str(PA.cmapss_dir()), "FD001")
    # эталон: опубликованная детекция (фон 60 циклов) и проверка исправного участка (фон 1–30, тревоги 31–60)
    det = pd.DataFrame([{**Av.detect_engine(g)[0], "unit": u} for u, g in d1.groupby("unit")])
    ref = json.load(open(ROOT / "reference_results/aviation/results.json"))["detection"]
    reference = {"published_spec": {k: C.load_spec("aviation")[k] for k in ["pot", "gev", "healthy_check"]},
                 "detected": {k: int(det[f"det_{k}"].notna().sum()) for k in ["gev", "pot"]},
                 "lead_median_run_start": {k: float(det[f"lead_{k}"].median()) for k in ["gev", "pot"]},
                 "false_alarm_engines_healthy_31_60_by_r": {f"r{q}": {m: int(det[f"fa_{m}_healthy_r{q}"].sum()) for m in ["gev", "pot"]} for q in [2, 3]}}
    reference["matches_reference_results"] = bool(reference["detected"] == ref["detected"]
                                                  and reference["lead_median_run_start"] == ref["lead_median"]
                                                  and reference["false_alarm_engines_healthy_31_60_by_r"] == ref["false_alarm_engines_healthy_31_60_by_r"])
    units = sorted(d1.unit.unique())
    eng = {}
    for u, g in d1.groupby("unit"):
        X = g[Av.S].values.astype(float); hi = Av.health_indicator(X, 30)
        eng[u] = {"hi": hi, "life": len(hi), "fit": Fitted(hi[:30], P["u_q"])}
    perm = np.random.RandomState(P["split_seed"]).permutation(units)
    halves = {"A": sorted(perm[:50].tolist()), "B": sorted(perm[50:].tolist())}

    def engine_eval(u, det, k):
        e = eng[u]; em = emissions(e["fit"], det, k, e["hi"][30:], r) + 31      # циклы подачи (1-based)
        fa = episodes([c for c in em if c <= 60], D)
        mon = [int(c) for c in em if c >= 61]
        first = mon[0] if mon else None
        lead = None if first is None else e["life"] - first
        thr = None if det == "cusum" else e["fit"].threshold(det, k)
        return {"unit": int(u), "fa": len(fa), "first_alarm_cycle": first, "lead": lead,
                "missed": first is None, "early": lead is not None and lead > 125, "thr": thr}

    def cal_count(det, k, us):
        if det == "pot" and not all(np.isfinite(eng[u]["fit"].threshold("pot", k)) for u in us):
            return None
        return sum(engine_eval(u, det, k)["fa"] for u in us)

    budget = budget_rule(P, 50 * 30.0)
    folds, per_engine, nominal_rows, posthoc = {}, {det: [] for det in DETECTORS}, {det: [] for det in DETECTORS}, {}
    for cal_h, test_h in [("A", "B"), ("B", "A")]:
        folds[f"calibrate_{cal_h}_test_{test_h}"] = {}
        for det in DETECTORS:
            tn = tune(det, lambda k: cal_count(det, k, halves[cal_h]), budget["allowed_calibration_alarms"])
            folds[f"calibrate_{cal_h}_test_{test_h}"][det] = tn
            per_engine[det] += [{**engine_eval(u, det, tn["knob"]), "fold": test_h} for u in halves[test_h]]
            if not tn["budget_attainable"]:      # post hoc: см. tune_fallback_posthoc
                fb = tune_fallback_posthoc(det, lambda k: cal_count(det, k, halves[cal_h]))
                folds[f"calibrate_{cal_h}_test_{test_h}"][det]["posthoc_fallback"] = fb
                posthoc.setdefault(det, []).extend({**engine_eval(u, det, fb["knob"]), "fold": test_h} for u in halves[test_h])
    kn = {det: nominal_knob(det, P) for det in DETECTORS}
    for det in DETECTORS:
        nominal_rows[det] = [engine_eval(u, det, kn[det]) for u in units]
    rows = {det: summarize_engines(pd.DataFrame(per_engine[det]), P) for det in DETECTORS}
    nominal = {det: {"knob": kn[det], **summarize_engines(pd.DataFrame(nominal_rows[det]), P)} for det in DETECTORS}
    E = {det: pd.DataFrame(per_engine[det]).set_index("unit").sort_index() for det in DETECTORS}
    pd.concat({det: E[det] for det in DETECTORS}, names=["detector"]).to_csv(out / "aviation_per_engine.csv")
    paired = {det: paired_bootstrap(E["pot"], E[det], P["bootstrap"]) for det in ["quantile", "mad", "cusum"]}
    same = same_cutoff(E["quantile"].thr.values, E["mad"].thr.values, bool((E["quantile"].first_alarm_cycle.fillna(-1) == E["mad"].first_alarm_cycle.fillna(-1)).all() and (E["quantile"].fa == E["mad"].fa).all()))
    return {"status": "ok", "n_engines": len(units), "halves": halves, "reference": reference, "budget": budget,
            "exposure": {"calibration_cycles_per_fold": 1500, "test_healthy_cycles_pooled": 3000},
            "folds": folds, "calibrated": rows, "nominal": nominal, "paired_pot_minus_baseline": paired,
            "posthoc_fallback": {det: summarize_engines(pd.DataFrame(v), P) for det, v in posthoc.items()},
            "same_cutoff": same, "operating_curve": operating_curve(eng, units, engine_eval),
            "diagnostics": {  # описательно, на выбор настроек не влияет: почему пороги POT и квантиля упираются в максимум фона
                "gpd_xi_negative_engines": int(sum(eng[u]["fit"].gpd[1] < 0 for u in units)),
                "gpd_xi_median": float(np.median([eng[u]["fit"].gpd[1] for u in units])),
                "gpd_n_excesses": int(round(eng[units[0]]["fit"].gpd[3] * 30)),
                "healthy_cycles_above_background_max": float(np.mean([np.mean(eng[u]["hi"][30:60] > eng[u]["hi"][:30].max()) for u in units]))}}


def summarize_engines(D_, P):
    n = len(D_); lead = D_.lead.dropna()
    rng = np.random.RandomState(0); idx = np.arange(n)
    bs_med = []
    for _ in range(P["bootstrap"]):
        s = D_.iloc[rng.choice(idx, n)]; l = s.lead.dropna()
        bs_med.append(np.median(l) if len(l) else np.nan)
    miss = int(D_.missed.sum()); ci = stats.binomtest(miss, n).proportion_ci() if n else None
    return {"n_test_engines": n, "test_fa": poisson_ci(int(D_.fa.sum()), 30.0 * n, 1000.0),
            "engines_with_fa": int((D_.fa > 0).sum()),
            "missed": miss, "missed_ci95": [float(ci.low), float(ci.high)],
            "early_alarms": int(D_.early.sum()),
            "lead_median": float(lead.median()) if len(lead) else None,
            "lead_median_ci95": [float(np.nanpercentile(bs_med, 2.5)), float(np.nanpercentile(bs_med, 97.5))],
            "lead_iqr": [float(lead.quantile(.25)), float(lead.quantile(.75))] if len(lead) else None,
            "lead_median_excluding_early": float(D_[~D_.early].lead.dropna().median()) if (~D_.early & ~D_.missed).any() else None,
            "threshold_median": None if D_.thr.isna().all() else float(D_.thr.median())}


def paired_bootstrap(A, B_, nb):
    """POT минус базовый детектор по тем же двигателям: разность медиан упреждения и разность числа ложных тревог."""
    rng = np.random.RandomState(1); u = A.index.values; n = len(u)
    dl, df = [], []
    for _ in range(nb):
        s = rng.choice(u, n)
        dl.append(np.nanmedian(A.loc[s].lead.astype(float)) - np.nanmedian(B_.loc[s].lead.astype(float)))
        df.append(A.loc[s].fa.sum() - B_.loc[s].fa.sum())
    obs_l = float(np.nanmedian(A.lead.astype(float)) - np.nanmedian(B_.lead.astype(float)))
    return {"lead_median_diff": obs_l, "lead_median_diff_ci95": [float(np.percentile(dl, 2.5)), float(np.percentile(dl, 97.5))],
            "fa_diff": int(A.fa.sum() - B_.fa.sum()), "fa_diff_ci95": [float(np.percentile(df, 2.5)), float(np.percentile(df, 97.5))]}


def operating_curve(eng, units, engine_eval):
    """Описательно, по всем 100 двигателям (настройки здесь НЕ выбираются): для каждого уровня ложных тревог — самое
    чувствительное значение ручки, при котором частота на 31–60 не выше уровня; медиана упреждения и пропуски."""
    levels = [0.0, 1.0, 2.0, 5.0, 10.0]; res = {}
    for det in DETECTORS:
        grid = conservative_order(det)[:: (4 if det != "cusum" else 3)]
        pts = []
        for k in grid:
            if det == "pot" and not all(np.isfinite(eng[u]["fit"].threshold("pot", k)) for u in units):
                continue
            ev = pd.DataFrame([engine_eval(u, det, k) for u in units])
            pts.append((float(k), 1000 * ev.fa.sum() / 3000.0, float(ev.lead.median()) if ev.lead.notna().any() else None, int(ev.missed.sum())))
        out = {}
        for L in levels:              # как tune: от консервативного до первого нарушения уровня
            best = None
            for p in pts:
                if p[1] > L:
                    break
                best = p
            out[f"fa<={L:g}"] = None if best is None else dict(zip(["knob", "fa_per_1000", "lead_median", "missed"], best))
        res[det] = out
    return res


# ------------------------------------------------------------------ 3. S&P 500
def run_finance(out):
    import paths as PA
    import finance_sp500_pipeline as Fi
    P = PROTOCOL["finance"]; r = P["r"]
    R, _, _ = Fi.load(str(PA.sp500_dir()))
    pub, m = Fi.detect_market(R); L = (-m).values; dates = [str(x.date()) for x in R.index]
    ref = json.load(open(ROOT / "reference_results/finance/results.json"))["detection"]
    reference = {"published_spec": C.load_spec("finance")["pot"], "thr_pot": pub["thr_pot"], "xi_pot": pub["xi_pot"],
                 "extreme_days": list(pub["extreme_days"]), "baseline_period": pub["baseline_period"],
                 "n_test_days": pub["n_test_days"], "declustered": pub["declustered"],
                 "matches_reference_results": bool(np.isclose(pub["thr_pot"], ref["thr_pot"], rtol=1e-9)
                                                   and list(pub["extreme_days"]) == list(ref["extreme_days"]))}
    b0, b1 = P["background"]; c0, c1 = P["calibration"]; t0 = P["test"][0]; t1 = len(L)
    fit = Fitted(L[b0:b1], P["u_q"]); budget = budget_rule(P, float(c1 - c0))
    def cal_count(det, k):
        if det == "pot" and not np.isfinite(fit.threshold("pot", k)):
            return None
        return len(emissions(fit, det, k, L[c0:c1], r))
    def evaluate(det, k):
        e = emissions(fit, det, k, L[t0:t1], r) + t0
        thr = None if det == "cusum" else fit.threshold(det, k)
        exc = [] if thr is None else [dates[i] for i in np.flatnonzero(L[t0:t1] > thr) + t0]
        return {"threshold": thr, "alarm_dates": [dates[i] for i in e], "exceedance_days": exc,
                "test_alarms": poisson_ci(len(e), t1 - t0, 1.0),
                "clusters": {f"gap_{g}": len(episodes(e, g)) for g in P["cluster_gaps"]},
                "overlap_with_published_extreme_days": len(set(dates[i] for i in e) & set(pub["extreme_days"]))}
    rows, nominal = {}, {}
    for det in DETECTORS:
        tn = tune(det, lambda k: cal_count(det, k), budget["allowed_calibration_alarms"])
        rows[det] = {"knob_name": knob_label(det), **tn, "cal_alarms_rate": poisson_ci(tn["cal_alarms"], c1 - c0, 1.0), **evaluate(det, tn["knob"])}
        kn = nominal_knob(det, P)
        nominal[det] = {"knob": kn, "cal_alarms_rate": poisson_ci(cal_count(det, kn) or 0, c1 - c0, 1.0), **evaluate(det, kn)}
    return {"status": "ok", "n_days_score": len(L), "periods": {"background": [dates[b0], dates[b1 - 1]],
            "calibration": [dates[c0], dates[c1 - 1]], "test": [dates[t0], dates[t1 - 1]]},
            "event_labels": "missing: no independently defined event dates", "reference": reference, "budget": budget,
            "calibrated": rows, "nominal": nominal,
            "same_cutoff": same_cutoff([rows["quantile"]["threshold"]], [rows["mad"]["threshold"]],
                                       rows["quantile"]["alarm_dates"] == rows["mad"]["alarm_dates"]),
            "same_cutoff_pot_quantile": same_cutoff([rows["pot"]["threshold"]], [rows["quantile"]["threshold"]],
                                                    rows["pot"]["alarm_dates"] == rows["quantile"]["alarm_dates"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "baselines"))
    ap.add_argument("--only", nargs="*", choices=["brain", "aviation", "finance"])
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    json.dump({"protocol": PROTOCOL, "detectors": {d: knob_label(d) for d in DETECTORS}, "cusum_K": CUSUM_K,
               "same_cutoff_rel": SAME_CUTOFF_REL, "git_head": git_head(), "script_md5": __import__("hashlib").md5(Path(__file__).read_bytes()).hexdigest(), "written": time.strftime("%Y-%m-%d %H:%M:%S")},
              open(out / "protocol.json", "w"), ensure_ascii=False, indent=1)
    for name, fn in [("brain", run_brain), ("aviation", run_aviation), ("finance", run_finance)]:
        if a.only and name not in a.only:
            continue
        t = time.time(); res = fn(out); res["runtime_s"] = round(time.time() - t, 1)
        json.dump(res, open(out / f"{name}.json", "w"), ensure_ascii=False, indent=1, default=float)
        print(f"{name}: {res['status']} ({res['runtime_s']} s)", flush=True)
    import baseline_report
    baseline_report.write(out)


if __name__ == "__main__":
    main()
