"""Momentum rotasyonu (göreli güç) — güvenilirlik testiyle aynı coin evreni ve walk-forward süreciyle.

Kural: Her pazartesi 00:00 UTC'de, o ayın hacme göre ilk MOM_UNIVERSE coini arasından son L günde en çok
yükselen K coin eşit ağırlıkla alınır ve bir hafta tutulur. Sıralama yalnız o ana kadar kapanmış günlük mumlarla
yapılır; işlem pazar kapanış fiyatından (= pazartesi açılışı) varsayılır. Portföy değişimi (turnover) kadar
ücret + kayma düşülür.

Sonuçlar R değil, hesabın yüzdesi olarak verilir. Asıl soru: momentum, aynı evreni eşit ağırlıkla tutmaktan
(ve BTC'yi tutmaktan) daha iyi mi? Değilse, kazanç seçimden değil piyasanın genel yükselişinden geliyordur.

Çalıştır:  python momentum.py   (veri güvenilirlik testinin önbelleğinden okunur; yoksa indirilir)
"""
import itertools
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import config as C
from backtest import load
from robust import pool, quote_volume, monthly_universe, btc_regime, DAY

WEEK = 7 * DAY


def pm(r):
    """Haftalık getiri serisi (oran) için portföy ölçütleri."""
    r = np.asarray(r, float)
    n = len(r)
    if n < 2:
        return {"n": n}
    eq = np.cumprod(1 + r)
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    sd = float(r.std(ddof=1))
    rng = np.random.default_rng(0)
    means = r[rng.integers(0, n, (2000, n))].mean(axis=1) * 52
    lo, hi = np.percentile(means, [2.5, 97.5])
    total = float(eq[-1] - 1)
    return {"n": n, "total": round(total * 100, 1), "cagr": round(((1 + total) ** (52 / n) - 1) * 100, 1) if total > -1 else -100.0,
            "vol": round(sd * np.sqrt(52) * 100, 1), "sharpe": round(float(r.mean()) / sd * np.sqrt(52), 2) if sd > 0 else None,
            "max_dd": round(float((1 - eq / peak).max()) * 100, 1), "win_weeks": round(float((r > 0).mean()) * 100, 1),
            "ann_mean": round(float(r.mean()) * 52 * 100, 1), "ci_lo": round(float(lo) * 100, 1), "ci_hi": round(float(hi) * 100, 1),
            "t_stat": round(float(r.mean()) / (sd / np.sqrt(n)), 2) if sd > 0 else None}


def _sharpe(r):
    sd = np.std(r, ddof=1)
    return float(np.mean(r) / sd) if sd > 0 else -1e9


def build(source, days, n_universe, progress=None):
    _, syms = pool(source)
    data, errors = {}, []
    for i, s in enumerate(syms):
        try:
            d1 = load(source, s, days)["1d"]
            if len(d1) >= 20:
                data[s] = d1
        except Exception as e:
            errors.append(f"{s}: {str(e)[:80]}")
        if progress:
            progress(i + 1, len(syms) + 1)
    if "BTC/USDT" not in data:
        raise RuntimeError("BTC verisi alınamadı.")
    px = pd.DataFrame({s: pd.Series(d["close"].to_numpy(float), index=d["ts"].to_numpy() + DAY) for s, d in data.items()}).sort_index()
    t1 = int(px.index[-1])
    t0 = t1 - days * DAY
    starts, members = monthly_universe({s: quote_volume(d) for s, d in data.items()}, t0, t1, n_universe)
    idx = pd.to_datetime(px.index, unit="ms", utc=True)
    rb = np.array([t for t, d in zip(px.index, idx) if d.weekday() == 0 and t >= t0], dtype=np.int64)   # pazartesi 00:00
    cols = list(px.columns)
    now = px.reindex(rb).to_numpy()
    back = {L: px.reindex(rb - L * DAY).to_numpy() for L in C.MOM_GRID["lookback"]}
    mem = np.zeros(now.shape, bool)
    for i, t in enumerate(rb):
        k = int(np.searchsorted(starts, t, side="right")) - 1
        mem[i] = [c in members[k] for c in cols]
    reg_f = btc_regime(data["BTC/USDT"])
    reg = np.array([reg_f(int(t)) for t in rb])
    return {"rb": rb, "now": now, "back": back, "mem": mem, "reg": reg, "cols": cols, "btc": cols.index("BTC/USDT"),
            "t0": t0, "t1": t1, "errors": errors, "pool": len(syms), "loaded": len(data),
            "universe": [{"t": int(t), "symbols": sorted(m)} for t, m in zip(starts, members)]}


def simulate(E, pick, cost):
    """pick(i, ok, ret_ok) -> hedef ağırlık dizisi. Haftalık net getiriler ve seçilen coinler."""
    now, S = E["now"], E["now"].shape[1]
    prev, out, held = np.zeros(S), [], []
    for i in range(len(E["rb"]) - 1):
        ok = E["mem"][i] & np.isfinite(now[i]) & np.isfinite(now[i + 1])
        w = pick(i, ok)
        r = np.where(ok, now[i + 1] / now[i] - 1, 0.0)
        r = np.nan_to_num(r)
        gross = float((w * r).sum())
        out.append(gross - float(np.abs(w - prev).sum()) * cost)
        prev = w * (1 + r) / (1 + gross) if gross > -1 else np.zeros(S)
        held.append([E["cols"][j] for j in np.nonzero(w)[0]])
    return np.array(out), held


def momentum_pick(E, L, K, filt):
    now, back, S = E["now"], E["back"][L], E["now"].shape[1]

    def pick(i, ok):
        w = np.zeros(S)
        if filt == "btc" and E["reg"][i] <= 0:
            return w
        mom = now[i] / back[i] - 1
        good = np.nonzero(ok & np.isfinite(mom))[0]
        top = good[np.argsort(-mom[good])][:K]
        if filt == "abs":
            top = top[mom[top] > 0]
        w[top] = 1.0 / K
        return w
    return pick


def run(source, params=None, progress=None):
    P = {"days": C.BT_DAYS, "n_universe": C.MOM_UNIVERSE, "cost_mult": 1.0, **(params or {})}
    E = build(source, int(P["days"]), int(P["n_universe"]), progress)
    cost = (C.BT_FEE_PCT + C.BT_SLIPPAGE_PCT) / 100 * float(P["cost_mult"])   # yön başına
    rb, S = E["rb"], E["now"].shape[1]
    t_ret = rb[1:]                                           # her haftalık getirinin gerçekleştiği an

    G = C.MOM_GRID
    combos = [{"lookback": L, "top_k": K, "filter": f} for L, K, f in itertools.product(G["lookback"], G["top_k"], G["filter"])]
    series = [simulate(E, momentum_pick(E, c["lookback"], c["top_k"], c["filter"]), cost) for c in combos]

    def ew(i, ok):
        w = np.zeros(S)
        n = ok.sum()
        if n:
            w[ok] = 1.0 / n
        return w

    def btc_hold(i, ok):
        w = np.zeros(S)
        w[E["btc"]] = 1.0
        return w

    def btc_trend(i, ok):
        w = np.zeros(S)
        if E["reg"][i] > 0:
            w[E["btc"]] = 1.0
        return w

    r_ew, _ = simulate(E, ew, cost)
    r_btc, _ = simulate(E, btc_hold, cost)
    r_trend, _ = simulate(E, btc_trend, cost)
    r_fix, _ = simulate(E, momentum_pick(E, C.MOM_DEFAULT["lookback"], C.MOM_DEFAULT["top_k"], C.MOM_DEFAULT["filter"]), cost)

    first_test = E["t0"] + C.WF_TRAIN_DAYS * DAY             # walk-forward: güvenilirlik testiyle aynı pencereler
    windows, wf, wf_held, a = [], np.full(len(t_ret), np.nan), [None] * len(t_ret), first_test
    while a < E["t1"]:
        b = a + C.WF_TEST_DAYS * DAY
        if b > E["t1"] - 30 * DAY:
            b = E["t1"] + 1
        train = t_ret <= a                                    # pencere başlamadan gerçekleşmiş haftalar
        best, best_v = None, None
        if train.sum() >= C.MOM_MIN_TRAIN_WEEKS:
            for c, (r, _) in enumerate(series):
                v = _sharpe(r[train])
                if best_v is None or v > best_v:
                    best, best_v = c, v
        test = (rb[:-1] >= a) & (rb[:-1] < b)                 # pencere içinde başlayan haftalar
        if best is not None:
            wf[test] = series[best][0][test]
            for i in np.nonzero(test)[0]:
                wf_held[i] = series[best][1][i]
        m = pm(series[best][0][test]) if best is not None else {"n": 0}
        windows.append({"from": int(a), "to": int(b), "params": combos[best] if best is not None else None,
                        "train_sharpe": None if best_v is None else round(best_v * np.sqrt(52), 2),
                        "total": m.get("total"), "ew_total": pm(r_ew[test]).get("total"), "btc_total": pm(r_btc[test]).get("total")})
        a = b

    T = ~np.isnan(wf)                                        # test dönemi haftaları
    hind = max(range(len(combos)), key=lambda c: _sharpe(series[c][0][T]))
    excess = wf[T] - r_ew[T]
    m_wf, m_ex = pm(wf[T]), pm(excess)
    better = sum(1 for r, _ in series if pm(r[T]).get("total", -1e9) > pm(r_ew[T]).get("total", 0))

    if m_wf["n"] < 26:
        verdict = "Test dönemi çok kısa, sonuç anlamlı değil."
    elif m_ex["ci_lo"] > 0:
        verdict = ("Momentum, ayarlar önceden bilinmeden seçildiğinde bile aynı coinleri eşit ağırlıkla tutmaktan anlamlı "
                   "derecede iyi: seçimin gerçek bir katkısı var gibi görünüyor. Yine de sanal işlemle doğrula.")
    elif m_ex["ann_mean"] > 0:
        verdict = ("Momentum, eşit ağırlıklı evrenden daha iyi ama fark istatistiksel olarak anlamlı değil "
                   "(güven aralığı sıfırı kapsıyor): şansla açıklanabilir.")
    else:
        verdict = ("Momentum, aynı coinleri eşit ağırlıkla tutmaktan daha iyi değil: kazanç (varsa) seçimden değil, "
                   "piyasanın genel hareketinden geliyor.")

    def curve(r):
        eq, out = 1.0, []
        for t, x in zip(t_ret[T], r):
            eq *= 1 + x
            out.append([int(t), round((eq - 1) * 100, 2)])
        return out

    last = next((h for h in reversed(wf_held) if h is not None), [])
    return {
        "generated": datetime.now(timezone.utc).isoformat(), "params": P, "grid": G, "n_combos": len(combos),
        "t0": int(E["t0"]), "first_test": int(first_test), "t1": int(E["t1"]),
        "fee_pct": C.BT_FEE_PCT, "slippage_pct": C.BT_SLIPPAGE_PCT, "pool": E["pool"], "loaded": E["loaded"],
        "wf": m_wf, "excess": m_ex, "ew": pm(r_ew[T]), "btc": pm(r_btc[T]), "btc_trend": pm(r_trend[T]),
        "fixed": pm(r_fix[T]), "fixed_params": C.MOM_DEFAULT,
        "hindsight": pm(series[hind][0][T]), "hindsight_params": combos[hind],
        "n_better": better, "windows": windows, "verdict": verdict, "last_held": last,
        "curves": {"wf": curve(wf[T]), "ew": curve(r_ew[T]), "btc": curve(r_btc[T])},
    }


if __name__ == "__main__":
    import argparse
    import time
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--days", type=int, default=C.BT_DAYS)
    a = ap.parse_args()
    from datasource import BinanceSource, DemoSource
    t = time.time()
    res = run(DemoSource() if a.demo else BinanceSource(), {"days": a.days})
    with open("momentum_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f)
    print(f"{time.time() - t:.0f} sn")
    k = ("n", "total", "cagr", "sharpe", "max_dd", "ann_mean", "ci_lo", "ci_hi", "t_stat")
    for name in ("wf", "fixed", "hindsight", "ew", "btc", "btc_trend", "excess"):
        print(f"{name:<10}", {x: res[name].get(x) for x in k})
    print("geriye dönük en iyi:", res["hindsight_params"], "| eşit ağırlığı geçen ayar:", res["n_better"], "/", res["n_combos"])
    for w in res["windows"]:
        print(datetime.fromtimestamp(w["from"] / 1000, timezone.utc).date(), w["params"], "eğitim Sharpe", w["train_sharpe"],
              "| test %", w["total"], "| eşit ağırlık %", w["ew_total"], "| BTC %", w["btc_total"])
    print(res["verdict"])
