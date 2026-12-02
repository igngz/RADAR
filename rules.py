"""Klasik indikatör kuralları: walk-forward ile 1x ve kaldıraçlı (vadeli işlem) test.

Kurallar önceden sabitlendi (sonuca bakılarak eklenmedi):
  Donchian kırılımı, EMA kesişimi, MACD, RSI ortalamaya dönüş, Supertrend.
Her kuralın küçük bir ayar ızgarası ve "yalnız long" / "long + short" seçeneği vardır.

Varsayımlar:
- Günlük mumlar. Sinyal, kapanmış günlük mumla hesaplanır; işlem ertesi günün açılışında yapılır (geleceğe bakmaz).
- Hesap RULE_ASSETS arasında eşit bölünür; her coin ayrı bir izole marjin hesabıdır. Pozisyona girerken o alt hesabın
  tamamı teminat yapılır, büyüklük = teminat x kaldıraç (işlem süresince sabit, yeniden dengeleme yok).
- Vadeli ücret + kayma (yön başına, büyüklük üzerinden), günlük funding (long öder, short alır).
- Gün içinde fiyat likidasyon seviyesine değerse o alt hesabın teminatının tamamı gider.
- Walk-forward: ayar, 1x sonuçlarına göre ve yalnız pencereden önceki günlere bakılarak seçilir; aynı ayar 3x ve 5x'te
  de kullanılır. Böylece kaldıraç yalnızca büyüklüğü değiştirir, kararı değil.

Çalıştır:  python rules.py   (güvenilirlik testinin önbelleğini kullanır; yoksa indirir)
"""
import itertools
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import config as C
from backtest import load
from indicators import ema, rsi, macd, atr

DAY = 86400000
MM = 0.005                    # bakım marjini varsayımı


# ---------- Kurallar: her biri "kapanıştan sonra hedef pozisyon" dizisi döndürür (+1 long, -1 short, 0 nakit) ----------

def r_donchian(d, n, both):
    hi = d["high"].rolling(n).max().shift(1).to_numpy()
    lo_exit = d["low"].rolling(max(2, n // 2)).min().shift(1).to_numpy()
    lo = d["low"].rolling(n).min().shift(1).to_numpy()
    hi_exit = d["high"].rolling(max(2, n // 2)).max().shift(1).to_numpy()
    c = d["close"].to_numpy()
    out, p = np.zeros(len(c)), 0
    for i in range(len(c)):
        if np.isnan(hi[i]):
            continue
        if p == 1 and c[i] < lo_exit[i]:
            p = 0
        elif p == -1 and c[i] > hi_exit[i]:
            p = 0
        if p == 0 and c[i] > hi[i]:
            p = 1
        elif p == 0 and both and c[i] < lo[i]:
            p = -1
        out[i] = p
    return out


def r_ema_cross(d, fast, slow, both):
    f, s = ema(d["close"], fast).to_numpy(), ema(d["close"], slow).to_numpy()
    sig = np.where(np.isnan(s), 0, np.sign(f - s))
    return sig if both else np.maximum(sig, 0)


def r_macd(d, fast, slow, sig_n, both):
    line, sig, _ = macd(d["close"], fast, slow, sig_n)
    x = np.nan_to_num(np.sign((line - sig).to_numpy()))
    return x if both else np.maximum(x, 0)


def r_rsi(d, lo, hi, both):
    r = rsi(d["close"]).to_numpy()
    out, p = np.zeros(len(r)), 0
    for i in range(len(r)):
        if np.isnan(r[i]):
            continue
        if p == 1 and r[i] > 50:
            p = 0
        elif p == -1 and r[i] < 50:
            p = 0
        if p == 0 and r[i] < lo:
            p = 1
        elif p == 0 and both and r[i] > hi:
            p = -1
        out[i] = p
    return out


def r_supertrend(d, n, mult, both):
    h, l, c = d["high"].to_numpy(), d["low"].to_numpy(), d["close"].to_numpy()
    a = atr(d, n).to_numpy()
    mid = (h + l) / 2
    ub, lb = mid + mult * a, mid - mult * a
    out, trend = np.zeros(len(c)), 1
    fu, fl = np.nan, np.nan
    for i in range(len(c)):
        if np.isnan(a[i]):
            continue
        fu = ub[i] if np.isnan(fu) or ub[i] < fu or c[i - 1] > fu else fu
        fl = lb[i] if np.isnan(fl) or lb[i] > fl or c[i - 1] < fl else fl
        if trend == 1 and c[i] < fl:
            trend = -1
        elif trend == -1 and c[i] > fu:
            trend = 1
        out[i] = trend if (both or trend == 1) else 0
    return out


RULES = {
    "donchian": {"name": "Donchian kırılımı", "fn": r_donchian, "grid": [{"n": 20}, {"n": 55}],
                 "desc": lambda p: f"{p['n']} günlük zirve kırılınca gir, {p['n'] // 2} günlük dip kırılınca çık"},
    "ema": {"name": "EMA kesişimi", "fn": r_ema_cross, "grid": [{"fast": 10, "slow": 30}, {"fast": 20, "slow": 50}, {"fast": 50, "slow": 200}],
            "desc": lambda p: f"EMA{p['fast']} / EMA{p['slow']}"},
    "macd": {"name": "MACD", "fn": r_macd, "grid": [{"fast": 12, "slow": 26, "sig_n": 9}, {"fast": 24, "slow": 52, "sig_n": 18}],
             "desc": lambda p: f"MACD({p['fast']},{p['slow']},{p['sig_n']}) sinyal çizgisinin üstü/altı"},
    "rsi": {"name": "RSI ortalamaya dönüş", "fn": r_rsi, "grid": [{"lo": 30, "hi": 70}, {"lo": 25, "hi": 75}],
            "desc": lambda p: f"RSI<{p['lo']} long, RSI>{p['hi']} short, 50'de çık"},
    "supertrend": {"name": "Supertrend", "fn": r_supertrend, "grid": [{"n": 10, "mult": 3}, {"n": 10, "mult": 2}],
                   "desc": lambda p: f"Supertrend({p['n']}, {p['mult']})"},
}


# ---------- Simülasyon ----------

def simulate(d, held, lev, i0):
    """held[j]: j. gün boyunca tutulan pozisyon (+1/-1/0). Başlangıç değeri 1. Günlük kapanış değerleri, işlem ve likidasyon sayısı."""
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    fee = (C.FUT_FEE_PCT + C.FUT_SLIPPAGE_PCT) / 100
    fund = C.FUNDING_PCT_DAY / 100
    cash, p, entry, margin = 1.0, 0, 0.0, 0.0
    vals, trades, liqs = np.zeros(len(c)), 0, 0
    for j in range(i0, len(c)):
        want = int(held[j])
        if want != p and p != 0:                              # açılışta kapat
            notional = margin * lev * o[j] / entry
            cash = max(0.0, margin + margin * lev * p * (o[j] / entry - 1) - fee * notional)
            p = 0
        if want != 0 and p == 0 and cash > 1e-9:              # açılışta aç: alt hesabın tamamı teminat
            margin = cash * (1 - fee * lev)
            entry, p, cash, trades = o[j], want, 0.0, trades + 1
        if p != 0:
            liq_px = entry * (1 - p * (1 / lev - MM))
            if (l[j] <= liq_px) if p == 1 else (h[j] >= liq_px):
                p, margin, cash, liqs = 0, 0.0, 0.0, liqs + 1  # likidasyon: teminatın tamamı gider
            else:
                margin -= p * fund * lev * margin * c[j] / entry   # long öder, short alır
        vals[j] = margin + margin * lev * p * (c[j] / entry - 1) if p != 0 else cash
    return vals, trades, liqs


def pm(r):
    """Günlük getiri serisi için ölçütler."""
    r = np.asarray(r, float)
    n = len(r)
    if n < 2:
        return {"n": n}
    eq = np.cumprod(1 + r)
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    sd = float(r.std(ddof=1))
    rng = np.random.default_rng(0)
    means = r[rng.integers(0, n, (2000, n))].mean(axis=1) * 365
    lo, hi = np.percentile(means, [2.5, 97.5])
    total = float(eq[-1] - 1)
    return {"n": n, "total": round(total * 100, 1),
            "cagr": round(((1 + total) ** (365 / n) - 1) * 100, 1) if total > -1 else -100.0,
            "sharpe": round(float(r.mean()) / sd * np.sqrt(365), 2) if sd > 0 else None,
            "max_dd": round(float((1 - eq / peak).max()) * 100, 1),
            "ann_mean": round(float(r.mean()) * 365 * 100, 1), "ci_lo": round(float(lo) * 100, 1), "ci_hi": round(float(hi) * 100, 1),
            "t_stat": round(float(r.mean()) / (sd / np.sqrt(n)), 2) if sd > 0 else None}


def _rets(v, i0):
    v = v[i0:]
    prev = np.concatenate([[1.0], v[:-1]])
    return np.where(prev > 0, v / np.where(prev > 0, prev, 1) - 1, 0.0)


def _sharpe(r):
    sd = np.std(r, ddof=1)
    return float(np.mean(r) / sd) if sd > 0 and len(r) > 30 else -1e9


def run(source, params=None, progress=None):
    P = {"days": C.BT_DAYS, **(params or {})}
    days = int(P["days"])
    data = {}
    for k, s in enumerate(C.RULE_ASSETS):
        d = load(source, s, days)["1d"].reset_index(drop=True)
        data[s] = d
        if progress:
            progress(k + 1, len(C.RULE_ASSETS) + len(RULES) + 1)
    # Ortak takvim: tüm coinlerin verisi olan günler
    common = sorted(set.intersection(*[set(d["ts"]) for d in data.values()]))
    data = {s: d[d["ts"].isin(common)].reset_index(drop=True) for s, d in data.items()}
    ts = data[C.RULE_ASSETS[0]]["ts"].to_numpy()
    t1 = int(ts[-1])
    t0 = t1 - days * DAY
    first_test = t0 + C.WF_TRAIN_DAYS * DAY
    i0 = int(np.searchsorted(ts, t0))                        # simülasyon başlangıcı (öncesi gösterge ısınması)
    it = int(np.searchsorted(ts, first_test))                # test başlangıcı
    w = 1.0 / len(data)

    # Pencereler (gün indeksiyle)
    bounds, a = [], first_test
    while a < t1:
        b = a + C.WF_TEST_DAYS * DAY
        if b > t1 - 30 * DAY:
            b = t1 + 1
        bounds.append((a, b))
        a = b

    def combined(vals_by_asset):
        v = sum(w * x for x in vals_by_asset)
        return v

    out_rules = []
    for k, (key, R) in enumerate(RULES.items()):
        combos = [dict(g, both=b) for g in R["grid"] for b in (False, True)]
        targets = [{s: R["fn"](d, **cmb) for s, d in data.items()} for cmb in combos]
        held_of = lambda tgt: np.concatenate([[0], tgt[:-1]])   # dünkü kapanışın hedefi bugün tutulur
        r1 = []                                               # her ayarın 1x birleşik günlük getirisi (i0'dan itibaren)
        for tg in targets:
            vals = [simulate(data[s], held_of(tg[s]), 1, i0)[0] for s in data]
            r1.append(_rets(combined(vals), i0))
        days_ts = ts[i0:]
        # walk-forward: her pencere için ayar, pencereden önce biten günlerin 1x Sharpe'ına göre
        choice, windows = np.full(len(ts), -1), []
        for a, b in bounds:
            train = days_ts < a
            best = max(range(len(combos)), key=lambda c: _sharpe(r1[c][train]))
            choice[(ts >= a) & (ts < b)] = best
            windows.append({"from": int(a), "to": int(b), "params": R["desc"](combos[best]), "both": combos[best]["both"],
                            "train_sharpe": round(_sharpe(r1[best][train]) * np.sqrt(365), 2)})
        res_lev = {}
        held_c = [{s: held_of(tg[s]) for s in data} for tg in targets]
        for lev in C.RULE_LEVERAGES:
            vals_assets, n_tr, n_liq = [], 0, 0
            for s in data:
                held = np.zeros(len(ts))
                for j in range(it, len(ts)):                  # test dönemi: o günün penceresinin ayarı
                    held[j] = held_c[choice[j]][s][j]
                v, tr, lq = simulate(data[s], held, lev, it)
                vals_assets.append(v)
                n_tr, n_liq = n_tr + tr, n_liq + lq
            m = pm(_rets(combined(vals_assets), it))
            m.update(trades=n_tr, liquidations=n_liq)
            res_lev[str(lev)] = m
            if lev == 1:
                curve = combined(vals_assets)[it:]
        for wi, (a, b) in enumerate(bounds):                  # pencere bazında 1x sonuç
            sel = (days_ts >= a) & (days_ts < b)
            c = int(choice[(ts >= a) & (ts < b)][0])
            windows[wi]["total"] = pm(r1[c][sel]).get("total")
        test = days_ts >= first_test
        hind = max(range(len(combos)), key=lambda c: _sharpe(r1[c][test]))
        step = max(1, len(curve) // 250)
        out_rules.append({"key": key, "name": R["name"], "lev": res_lev, "windows": windows,
                          "hindsight": pm(r1[hind][test]), "hindsight_params": R["desc"](combos[hind]) + (" · long+short" if combos[hind]["both"] else " · yalnız long"),
                          "curve": [[int(t), round((v - 1) * 100, 2)] for t, v in zip(ts[it:][::step], curve[::step])]})
        if progress:
            progress(len(C.RULE_ASSETS) + k + 1, len(C.RULE_ASSETS) + len(RULES) + 1)

    hold = {}                                                 # kıyas: aynı coinleri eşit ağırlıkla tutmak (1x long)
    for lev in C.RULE_LEVERAGES:
        vals, liqs = [], 0
        for s, d in data.items():
            held = np.zeros(len(ts))
            held[it:] = 1
            v, _, lq = simulate(d, held, lev, it)
            vals.append(v)
            liqs += lq
        m = pm(_rets(combined(vals), it))
        m.update(trades=len(data), liquidations=liqs)
        hold[str(lev)] = m
    btc = data["BTC/USDT"] if "BTC/USDT" in data else None
    bh_btc = round((btc["close"].iloc[-1] / btc["open"].iloc[it] - 1) * 100, 1) if btc is not None else None

    ok = [r for r in out_rules if r["lev"]["1"].get("ci_lo", -1) > 0]
    beat = [r for r in out_rules if (r["lev"]["1"].get("total") or -1e9) > (hold["1"].get("total") or 0)]
    if ok:
        verdict = (f"{', '.join(r['name'] for r in ok)}: 1x walk-forward sonucu sıfırın anlamlı derecede üstünde. "
                   f"{len(RULES)} kural denendiği için yine de şans payı var; sanal işlemle doğrula.")
    else:
        verdict = (f"Hiçbir kuralın 1x walk-forward sonucu istatistiksel olarak anlamlı değil (güven aralıkları sıfırı kapsıyor). "
                   f"{len(beat)}/{len(RULES)} kural, aynı coinleri tutmaktan daha iyi sonuç verdi. Kaldıraç bu tabloyu değiştirmez; yalnızca kazancı ve kaybı büyütür.")
    return {"generated": datetime.now(timezone.utc).isoformat(), "params": P, "assets": list(data), "leverages": C.RULE_LEVERAGES,
            "t0": int(t0), "first_test": int(first_test), "t1": t1, "fee_pct": C.FUT_FEE_PCT, "slippage_pct": C.FUT_SLIPPAGE_PCT,
            "funding_pct_day": C.FUNDING_PCT_DAY, "rules": out_rules, "hold": hold, "btc_bh": bh_btc, "verdict": verdict}


if __name__ == "__main__":
    import argparse
    import time
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    from datasource import BinanceSource, DemoSource
    t = time.time()
    res = run(DemoSource() if a.demo else BinanceSource())
    with open("rules_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f)
    print(f"{time.time() - t:.0f} sn · test {datetime.fromtimestamp(res['first_test'] / 1000, timezone.utc).date()} – "
          f"{datetime.fromtimestamp(res['t1'] / 1000, timezone.utc).date()} · {', '.join(res['assets'])}")
    k = ("total", "cagr", "sharpe", "max_dd", "ci_lo", "ci_hi", "t_stat", "trades", "liquidations")
    for r in res["rules"] + [{"name": "Eşit ağırlık tut", "lev": res["hold"], "windows": []}]:
        for lev in ("1", "3", "5"):
            print(f"{r['name']:<22} {lev}x", {x: r["lev"][lev].get(x) for x in k})
        for w in r["windows"]:
            print("     ", datetime.fromtimestamp(w["from"] / 1000, timezone.utc).date(), w["params"], "long+short" if w["both"] else "yalnız long", "| 1x %", w["total"])
    print("BTC al-tut %", res["btc_bh"])
    print(res["verdict"])
