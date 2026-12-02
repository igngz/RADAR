"""Güvenilirlik testi: normal backtest'in iki iyimserlik kaynağını giderir.

1) Hayatta kalan coin yanlılığı: Normal backtest bugün hacmi en yüksek coinleri 4 yıl geriye uygular; bugün popüler
   olanlar zaten geçmişte çok yükselmiş olanlardır. Burada aday havuzu (bugünkü ilk coinler + geçmişte büyük olan
   coinler) her ay başında, O AYA KADARKİ 30 günlük hacme göre sıralanır; yalnız o ayın ilk N coininde işlem açılır.
   Binance'ten tamamen kalkmış coinlerin verisi alınamadığı için yanlılık sıfırlanmaz, ama büyük ölçüde azalır.

2) Aşırı uyum: Ayarlar (skor, stop, ADX) tüm geçmişe bakılarak seçilirse sonuç iyimser olur. Walk-forward testinde
   her test penceresi için ayar YALNIZCA o pencereden önceki işlemlere bakılarak seçilir, sonra pencerede denenir.
   Raporlanan sonuç bu "görülmemiş" pencerelerin toplamıdır.

Ayrıca config.WF_VARIANTS içindeki strateji varyantları (yalnız long, BTC rejim filtresi, iz süren stop...) aynı
süreçten geçirilip yan yana karşılaştırılır.

Çalıştır:  python robust.py            (Binance verisi; ilk seferde veri indirmesi uzun sürer)
           python robust.py --demo     (sentetik veri)
"""
import itertools
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import config as C
from backtest import load, prepare, trades_for, metrics, _symbols, buy_hold
from datasource import excluded
from indicators import ema

DAY = 86400000


def pool(source):
    cur = _symbols(source, C.WF_POOL_TOP)
    out = list(cur)
    for b in C.WF_LEGACY:
        s = f"{b}/USDT"
        if s not in out and not excluded(s):
            out.append(s)
    return cur, out


def quote_volume(df1d):
    """Günlük işlem hacmi (USDT) ve günlük mumun kapanış zamanı."""
    return df1d["ts"].to_numpy() + DAY, (df1d["close"] * df1d["volume"]).to_numpy(float)


def monthly_universe(qv, t0, t1, n):
    """Her ay başında, o ana kadar kapanmış son 30 günün hacmine göre ilk n coin."""
    starts = [t0] + [int(x.value // 10**6) for x in pd.date_range(pd.Timestamp(t0, unit="ms", tz="UTC"),
                                                                    pd.Timestamp(t1, unit="ms", tz="UTC"), freq="MS")
                     if int(x.value // 10**6) > t0]
    members = []
    for m in starts:
        rank = []
        for sym, (close_ts, vol) in qv.items():
            k = int(np.searchsorted(close_ts, m, side="right"))   # m anına kadar kapanmış günlük mum sayısı
            if k >= 20:                                           # en az 20 günlük işlem geçmişi
                rank.append((float(vol[max(0, k - 30):k].sum()), sym))
        members.append({s for _, s in sorted(rank, reverse=True)[:n]})
    return np.array(starts), members


def btc_regime(df1d):
    """BTC günlük kapanışı EMA200'ün üstünde: +1, altında: -1, yetersiz veri: 0 (yalnız kapanmış mumlar)."""
    close_ts = df1d["ts"].to_numpy() + DAY
    sign = np.sign((df1d["close"] - ema(df1d["close"], 200)).to_numpy(float))
    sign = np.nan_to_num(sign, nan=0.0)

    def f(t):
        k = int(np.searchsorted(close_ts, t, side="right")) - 1
        return int(sign[k]) if k >= 0 else 0
    return f


def _lower(r):
    """Seçim ölçütü: beklentinin bir standart hata altı (az işlemli şanslı ayarları cezalandırır)."""
    return float(np.mean(r) - np.std(r, ddof=1) / np.sqrt(len(r)))


def _short(P):
    return {k: P[k] for k in ("min_score", "stop_atr", "min_adx")}


def build_env(source, P, progress=None, extra_steps=0):
    """Veriyi yükler, coin evrenini kurar ve her coini bir kez hazırlar (tüm varyantlar bunu paylaşır)."""
    days, N = int(P["days"]), int(P["n_symbols"])
    current, syms = pool(source)
    total = 2 * len(syms) + extra_steps
    data, errors = {}, []
    for i, s in enumerate(syms):
        try:
            dfs = load(source, s, days)
            if len(dfs["1h"]) < 100 or len(dfs["1d"]) < 20:
                raise ValueError("yetersiz veri")
            data[s] = dfs
        except Exception as e:
            errors.append(f"{s}: {str(e)[:80]}")
        if progress:
            progress(i + 1, total)
    if not data:
        raise RuntimeError("Hiçbir coin için veri alınamadı. " + "; ".join(errors[:3]))

    t1 = max(int(d["1h"]["ts"].iloc[-1]) for d in data.values())
    t0 = t1 - days * DAY
    first_test = t0 + C.WF_TRAIN_DAYS * DAY
    if first_test >= t1 - 30 * DAY:
        raise RuntimeError(f"Dönem çok kısa: en az {C.WF_TRAIN_DAYS + 30} gün gerekir.")
    starts, members = monthly_universe({s: quote_volume(d["1d"]) for s, d in data.items()}, t0, t1, N)
    regime = btc_regime(data["BTC/USDT"]["1d"]) if "BTC/USDT" in data else None
    in_any = set().union(*members)
    today_top = [s for s in current if s in data][:N]       # normal backtest'in (yanlı) evreni
    ctxs, bh = {}, {}
    for i, s in enumerate(syms):
        if s in data and (s in in_any or s in today_top):
            ctxs[s] = prepare(data[s], days)
            if s == "BTC/USDT":
                bh["BTC/USDT"] = round(buy_hold(ctxs[s], first_test)[0], 1)
        if progress:
            progress(len(syms) + i + 1, total)

    def allowed_for(sym):
        def f(t):
            k = int(np.searchsorted(starts, t, side="right")) - 1
            return k >= 0 and sym in members[k]
        return f

    return {"ctxs": ctxs, "allowed": {s: allowed_for(s) for s in ctxs if s in in_any}, "regime": regime,
            "starts": starts, "members": members, "t0": t0, "t1": t1, "first_test": first_test,
            "today_top": today_top, "errors": errors, "pool": len(syms), "loaded": len(data), "bh": bh,
            "step": total - extra_steps, "total": total}


def evaluate(env, P):
    """Bir strateji varyantı için: tüm ayar ızgarası, walk-forward ve karşılaştırma satırları."""
    G = C.WF_GRID
    combos = [dict(P, min_score=a, stop_atr=b, min_adx=c) for a, b, c in itertools.product(G["min_score"], G["stop_atr"], G["min_adx"])]
    by_combo = [[] for _ in combos]
    fixed, biased = [], []
    for s, ctx in env["ctxs"].items():
        allow = env["allowed"].get(s)
        if allow is not None:
            for c, Pc in enumerate(combos):
                by_combo[c] += trades_for(ctx, s, Pc, allow, env["regime"])
            fixed += trades_for(ctx, s, P, allow, env["regime"])
        if s in env["today_top"]:
            biased += trades_for(ctx, s, P, None, env["regime"])

    t1, first_test = env["t1"], env["first_test"]
    windows, oos = [], []
    a = first_test
    while a < t1:
        b = a + C.WF_TEST_DAYS * DAY
        if b > t1 - 30 * DAY:                               # sondaki kısa artığı son pencereye kat
            b = t1 + 1
        best, best_v, best_n = None, None, 0
        for c, tr in enumerate(by_combo):
            r = np.array([x["r"] for x in tr if x["t_out"] < a])   # yalnız pencereden ÖNCE kapanmış işlemler
            if len(r) >= C.WF_MIN_TRAIN_TRADES:
                v = _lower(r)
                if best_v is None or v > best_v:
                    best, best_v, best_n = c, v, len(r)
        test = [x for x in by_combo[best] if a <= x["t_in"] < b] if best is not None else []
        oos += test
        tm = metrics(test)
        windows.append({"from": int(a), "to": int(b), "params": _short(combos[best]) if best is not None else None,
                        "train_n": best_n, "train_lower": None if best_v is None else round(best_v, 3),
                        "n": tm["n"], "expectancy": tm.get("expectancy"), "total_r": tm.get("total_r")})
        a = b

    after = lambda tr: [x for x in tr if x["t_in"] >= first_test]
    test_exp = []
    for tr in by_combo:                                     # geriye dönük en iyi ayar (geleceği görerek seçilmiş)
        r = [x["r"] for x in after(tr)]
        test_exp.append(float(np.mean(r)) if len(r) >= C.WF_MIN_TRAIN_TRADES else None)
    valid = [(v, c) for c, v in enumerate(test_exp) if v is not None]
    hind = max(valid)[1] if valid else None

    m_oos = metrics(oos)
    if m_oos["n"] < 30:
        verdict = f"Görülmemiş dönemlerde yalnızca {m_oos['n']} işlem oluştu: sonuç anlamlı değil."
    elif m_oos["ci_lo"] > 0:
        verdict = ("Walk-forward sonucu pozitif ve %95 güven aralığı sıfırın üstünde: kurallar, ayarlar önceden "
                   "bilinmeden de avantaj sağlamış görünüyor. Yine de gerçek paradan önce sanal işlemle doğrula.")
    elif m_oos["expectancy"] > 0:
        verdict = ("Walk-forward sonucu pozitif ama güven aralığı sıfırı kapsıyor: avantaj şansla açıklanabilir. "
                   "Normal backtest'teki sonuç büyük olasılıkla iyimser.")
    else:
        verdict = ("Ayarlar önceden bilinmeden seçildiğinde (walk-forward) beklenti sıfır ya da negatif: "
                   "normal backtest'teki kâr, ayarların geçmişe uydurulmasından ve/veya coin seçiminden geliyor.")

    curve, cum = [], 0.0
    for x in sorted(oos, key=lambda x: x["t_out"]):
        cum += x["r"]
        curve.append([x["t_out"], round(cum, 2)])
    step = max(1, len(curve) // 200)
    exits = {}
    for x in oos:
        exits[x["reason"]] = exits.get(x["reason"], 0) + 1
    return {
        "wf": m_oos, "wf_by_dir": {d: metrics([x for x in oos if x["dir"] == d]) for d in ("LONG", "SHORT")},
        "windows": windows, "verdict": verdict, "exits": exits,
        "fixed": metrics(after(fixed)), "fixed_params": _short(P), "biased": metrics(after(biased)),
        "hindsight": metrics(after(by_combo[hind])) if hind is not None else {"n": 0},
        "hindsight_params": _short(combos[hind]) if hind is not None else None,
        "n_positive": sum(1 for v in test_exp if v is not None and v > 0), "n_valid": len(valid),
        "traded": sorted({x["symbol"] for x in oos}),
        "curve": curve[::step] + ([curve[-1]] if curve and (len(curve) - 1) % step else []),
    }


def run(source, params=None, progress=None):
    P = {"min_score": C.PAPER_PARAMS["min_score"], "stop_atr": C.PAPER_PARAMS["stop_atr"], "min_adx": C.PAPER_PARAMS["min_adx"],
         "stop_snap": C.PAPER_PARAMS["stop_snap"], "n_symbols": C.BT_SYMBOLS, "days": C.BT_DAYS,
         "max_hold_h": C.BT_MAX_HOLD_H, "cost_mult": 1.0, **(params or {})}
    variants = C.WF_VARIANTS
    env = build_env(source, P, progress, extra_steps=len(variants))
    res, rows = None, []
    for i, v in enumerate(variants):
        r = evaluate(env, {**P, **v["set"]})
        if res is None:
            res = r                                         # ilk varyant (mevcut kurallar) ayrıntılı gösterilir
        rows.append({"name": v["name"], "set": v["set"], "wf": r["wf"], "fixed": r["fixed"], "hindsight": r["hindsight"],
                     "n_positive": r["n_positive"], "n_valid": r["n_valid"], "windows": [w["expectancy"] for w in r["windows"]],
                     "exits": r["exits"], "verdict": r["verdict"]})
        if progress:
            progress(env["step"] + i + 1, env["total"])
    res.update({
        "generated": datetime.now(timezone.utc).isoformat(), "params": P, "grid": C.WF_GRID,
        "n_combos": len(C.WF_GRID["min_score"]) * len(C.WF_GRID["stop_atr"]) * len(C.WF_GRID["min_adx"]),
        "t0": int(env["t0"]), "first_test": int(env["first_test"]), "t1": int(env["t1"]),
        "fee_pct": C.BT_FEE_PCT, "slippage_pct": C.BT_SLIPPAGE_PCT,
        "pool": env["pool"], "loaded": env["loaded"], "errors": env["errors"][:20],
        "universe": [{"t": int(t), "symbols": sorted(m)} for t, m in zip(env["starts"], env["members"])],
        "today_top": env["today_top"], "buy_hold": env["bh"], "variants": rows,
    })
    return res


if __name__ == "__main__":
    import argparse
    import time
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--symbols", type=int, default=C.BT_SYMBOLS)
    ap.add_argument("--days", type=int, default=C.BT_DAYS)
    a = ap.parse_args()
    from datasource import BinanceSource, DemoSource
    t = time.time()
    res = run(DemoSource() if a.demo else BinanceSource(), {"n_symbols": a.symbols, "days": a.days},
              lambda i, n: print(f"  {i}/{n}", flush=True))
    with open("robust_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f)
    print(f"{time.time() - t:.0f} sn")
    k = ("n", "expectancy", "ci_lo", "ci_hi", "t_stat", "total_r", "max_dd")
    for v in res["variants"]:
        print(f"{v['name']:<40}", "WF", {x: v["wf"].get(x) for x in k}, "| sabit", v["fixed"].get("expectancy"),
              "| geriye dönük", v["hindsight"].get("expectancy"), "| pozitif", f"{v['n_positive']}/{v['n_valid']}",
              "| pencereler", v["windows"])
