"""Backtest: aynı skor ve plan kurallarını geçmiş veride mum mum simüle eder.

Kurallar (canlı sistemle aynı):
- Her 4 saatlik mum kapanışında, o ana kadar KAPANMIŞ mumlarla sinyal hesaplanır (geleceğe bakılmaz).
- Giriş: sinyalden sonraki ilk 1 saatlik mumun açılışı.
- TP1'de pozisyonun yarısı kapanır, stop girişe çekilir; kalan TP2'ye veya girişe kadar taşınır.
- Aynı mumda hem stop hem hedef görülürse stop önce gerçekleşmiş sayılır (kötümser).
- Ücret ve kayma her işlemden düşülür. Sonuçlar R cinsindendir (1R = stop mesafesi kadar kayıp).
"""
import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from pathlib import Path

import config as C
from datasource import excluded
from signals import tf_precompute, tf_score_at, decide, sr_levels, build_plan

HOUR = 3600000
# Her zaman dilimi için çekilecek geçmiş (gün): ısınma payı + test süresi
def _lookback(tf, days):
    return {"1h": days + 5, "4h": days + 60, "1d": days + 400, "1w": 365 * 6, "1M": 365 * 8}[tf]


CACHE = Path(__file__).parent / C.CACHE_DIR


def _fresh(f):
    return f.exists() and time.time() - f.stat().st_mtime < C.CACHE_HOURS * 3600


def load(source, symbol, days):
    """Geçmiş veriyi çeker; gerçek veride diske kaydeder, böylece tekrar denemeler hızlıdır."""
    dfs = {}
    for tf in C.TIMEFRAMES:
        f = CACHE / f"{symbol.replace('/', '_')}_{tf}_{days}.pkl"
        if not source.demo and _fresh(f):
            dfs[tf] = pd.read_pickle(f)
            continue
        df = source.history(symbol, tf, _lookback(tf, days)).iloc[:-1].reset_index(drop=True)   # oluşan son mumu at
        if not source.demo:
            CACHE.mkdir(exist_ok=True)
            df.to_pickle(f)
        dfs[tf] = df
    return dfs


def _symbols(source, n):
    f = CACHE / f"symbols_{n}.json"
    if not source.demo and _fresh(f):
        syms = [s for s in json.loads(f.read_text(encoding="utf-8")) if not excluded(s)]
        if len(syms) == n:
            return syms
    syms = [x["symbol"] for x in source.symbols(n)]
    if not source.demo:
        CACHE.mkdir(exist_ok=True)
        f.write_text(json.dumps(syms), encoding="utf-8")
    return syms


def new_pos(s, entry, plan, risk):
    return {"s": s, "entry": entry, "stop": plan["stop"], "tp1": plan["tp1"], "tp2": plan["tp2"], "risk": risk,
            "rem": 1.0, "real": 0.0, "tp1_done": False, "closed": False, "reason": None}


def advance(p, lo, hi):
    """Bir saatlik mumu pozisyona uygular (backtest ve sanal işlem aynı fonksiyonu kullanır)."""
    s, entry, risk = p["s"], p["entry"], p["risk"]
    if (lo <= p["stop"]) if s == 1 else (hi >= p["stop"]):
        p["real"] += p["rem"] * s * (p["stop"] - entry) / risk
        p["rem"], p["closed"] = 0, True
        p["reason"] = "Stop" if not p["tp1_done"] else "TP1 sonrası girişe dönüş"
        return
    if not p["tp1_done"] and ((hi >= p["tp1"]) if s == 1 else (lo <= p["tp1"])):
        p["real"] += 0.5 * s * (p["tp1"] - entry) / risk
        p["rem"], p["tp1_done"], p["stop"] = 0.5, True, entry
        if (lo <= p["stop"]) if s == 1 else (hi >= p["stop"]):      # aynı mumda girişe dönüş: kötümser
            p["rem"], p["closed"], p["reason"] = 0, True, "TP1 sonrası girişe dönüş"
            return
    if p["tp1_done"] and ((hi >= p["tp2"]) if s == 1 else (lo <= p["tp2"])):
        p["real"] += p["rem"] * s * (p["tp2"] - entry) / risk
        p["rem"], p["closed"], p["reason"] = 0, True, "TP2"


def simulate(s, plan, j, ho, hh, hl, hc, end):
    """j. saatlik mumun açılışında girip pozisyonu yönetir. (R brüt, çıkış mum indeksi, neden, stop oranı)"""
    entry = ho[j]
    risk = s * (entry - plan["stop"])
    if risk <= 0 or s * (plan["tp1"] - entry) <= 0:
        return None
    p = new_pos(s, entry, plan, risk)
    k_exit, reason = end, "Zaman aşımı"
    for k in range(j, end + 1):
        advance(p, hl[k], hh[k])
        if p["closed"]:
            k_exit, reason = k, p["reason"]
            break
    else:
        p["real"] += p["rem"] * s * (hc[end] - entry) / risk
    return p["real"], k_exit, reason, risk / entry


def simulate_trail(s, stop, dist, j, ho, hh, hl, hc, end):
    """İz süren stop: hedef yok; stop, giriş sonrası en uç fiyatın 'dist' kadar gerisinden takip eder.
    Her mumda önce mevcut stop kontrol edilir, sonra o mumun ucuna göre stop güncellenir (geleceğe bakmaz)."""
    entry = ho[j]
    risk = s * (entry - stop)
    if risk <= 0:
        return None
    ext, moved = entry, False
    for k in range(j, end + 1):
        if (hl[k] <= stop) if s == 1 else (hh[k] >= stop):
            return s * (stop - entry) / risk, k, "İz süren stop" if moved else "Stop", risk / entry
        ext = max(ext, hh[k]) if s == 1 else min(ext, hl[k])
        new = ext - s * dist
        if s * (new - stop) > 0:
            stop, moved = new, True
    return s * (hc[end] - entry) / risk, end, "Zaman aşımı", risk / entry


def prepare(dfs, days):
    """Bir coin için parametreden bağımsız işleri bir kez yapar: her 4s kapanışında skor/yön adayları.
    Aynı hazırlık birçok parametre setiyle tekrar kullanılabilir (walk-forward testi bunu yapar)."""
    pre = {tf: tf_precompute(dfs[tf]) for tf in C.TIMEFRAMES}
    ts = {tf: dfs[tf]["ts"].to_numpy() for tf in C.TIMEFRAMES}
    h = dfs["1h"]
    hts, ho, hh, hl, hc = (h["ts"].to_numpy(), h["open"].to_numpy(float), h["high"].to_numpy(float),
                           h["low"].to_numpy(float), h["close"].to_numpy(float))
    t_start = hts[-1] - days * 86400000
    events = []
    for t in ts["4h"][ts["4h"] >= t_start]:
        n = {tf: int(np.searchsorted(ts[tf], t, side="right")) - 1 for tf in C.TIMEFRAMES}   # kapanmış mum sayısı
        dec = decide({tf: tf_score_at(pre[tf], n[tf]) for tf in C.TIMEFRAMES}, 0, 0)   # eşiksiz yön; eşikler sonra
        if not dec or dec["direction"] == "NEUTRAL":
            continue
        a, price = dec["avail"]["4h"]["atr"], dec["avail"]["4h"]["price"]
        if not a:
            continue
        j = int(np.searchsorted(hts, t, side="left"))
        if j >= len(hts) - 1 or hts[j] - t > HOUR:
            continue
        events.append({"t": int(t), "dir": dec["direction"], "score": dec["score"], "adx": dec["avail"]["4h"]["adx"] or 0,
                       "a": a, "price": price, "n4": n["4h"], "n1d": n["1d"], "j": j})
    return {"dfs": dfs, "events": events, "sr": {}, "hts": hts, "ho": ho, "hh": hh, "hl": hl, "hc": hc, "t_start": t_start}


def _sr(ctx, k):
    if k not in ctx["sr"]:                      # destek/direnç parametreden bağımsız: bir kez hesapla
        e, dfs = ctx["events"][k], ctx["dfs"]
        ctx["sr"][k] = sr_levels(e["price"], {"4h": dfs["4h"].iloc[max(0, e["n4"] - 200):e["n4"]],
                                              "1d": dfs["1d"].iloc[max(0, e["n1d"] - 200):e["n1d"]]})
    return ctx["sr"][k]


def trades_for(ctx, symbol, P, allowed=None, regime=None):
    """Hazırlanmış coin verisinde verilen parametrelerle işlemleri üretir.
    allowed(t): o anda coin işlem evreninde mi (None = her zaman).
    regime(t): piyasa rejimi +1 / -1 / 0 (P["regime"] açıksa yalnız rejim yönündeki işlemler açılır).
    P["long_only"]: short açılmaz. P["exit"] == "trail": hedef yerine iz süren stop."""
    hts, ho, hh, hl, hc = ctx["hts"], ctx["ho"], ctx["hh"], ctx["hl"], ctx["hc"]
    cost_pct = 2 * (C.BT_FEE_PCT + C.BT_SLIPPAGE_PCT) / 100 * P["cost_mult"]
    trail = P.get("exit") == "trail"
    trades, busy_until = [], 0
    for k, e in enumerate(ctx["events"]):
        t = e["t"]
        if t < busy_until or abs(e["score"]) < P["min_score"] or e["adx"] < P["min_adx"]:
            continue
        s = 1 if e["dir"] == "LONG" else -1
        if P.get("long_only") and s == -1:
            continue
        if P.get("regime") and regime is not None and regime(t) not in (0, s):
            continue
        if allowed is not None and not allowed(t):
            continue
        sup, res = _sr(ctx, k)
        plan = build_plan(e["dir"], e["price"], e["a"], sup, res, P["stop_atr"], P["stop_snap"])
        if plan["stop_pct"] < C.MIN_STOP_PCT or (not trail and plan["rr1"] < 1):
            continue
        j = e["j"]
        end = min(j + int(P["max_hold_h"]), len(hts) - 1)
        if trail:
            out = simulate_trail(s, plan["stop"], s * (e["price"] - plan["stop"]), j, ho, hh, hl, hc, end)
        else:
            out = simulate(s, plan, j, ho, hh, hl, hc, end)
        if not out:
            continue
        gross, k_exit, reason, stop_frac = out
        net = gross - cost_pct / stop_frac
        trades.append({"symbol": symbol, "dir": e["dir"], "score": round(e["score"], 1), "t_in": int(hts[j]),
                       "t_out": int(hts[k_exit]), "r": round(net, 3), "r_gross": round(gross, 3), "reason": reason,
                       "hours": int(k_exit - j), "stop_pct": round(stop_frac * 100, 2)})
        busy_until = hts[k_exit] + HOUR
    return trades


def buy_hold(ctx, t_from=None):
    """Dönem başından sona al-tut getirisi (%) ve başlangıç zamanı."""
    hts = ctx["hts"]
    first = max(0, int(np.searchsorted(hts, ctx["t_start"] if t_from is None else t_from)))
    first = min(first, len(hts) - 1)
    return float((ctx["hc"][-1] / ctx["ho"][first] - 1) * 100), int(hts[first])


def backtest_symbol(symbol, dfs, days, P):
    ctx = prepare(dfs, days)
    bh, t0 = buy_hold(ctx)
    return trades_for(ctx, symbol, P), bh, t0


def significance(r, n_boot=2000):
    """Beklentinin sıfırdan farkı ne kadar güvenilir: t-değeri ve %95 bootstrap güven aralığı (R)."""
    n = len(r)
    if n < 2:
        return {"t_stat": None, "ci_lo": None, "ci_hi": None}
    sd = float(np.std(r, ddof=1))
    t = float(np.mean(r)) / (sd / np.sqrt(n)) if sd > 0 else None
    rng = np.random.default_rng(0)                 # sabit tohum: aynı veride aynı aralık
    means = r[rng.integers(0, n, (n_boot, n))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"t_stat": None if t is None else round(t, 2), "ci_lo": round(float(lo), 3), "ci_hi": round(float(hi), 3)}


def metrics(tr):
    if not tr:
        return {"n": 0}
    r = np.array([x["r"] for x in sorted(tr, key=lambda x: x["t_out"])])
    gross = float(np.mean([x["r_gross"] for x in tr]))
    wins, losses = r[r > 0], r[r <= 0]
    cum = np.cumsum(r)
    dd = float((np.maximum.accumulate(np.concatenate([[0], cum])) - np.concatenate([[0], cum])).max())
    streak = best = 0
    for x in r:
        streak = streak + 1 if x <= 0 else 0
        best = max(best, streak)
    return {**significance(r),
        "n": int(len(r)), "win_rate": round(float((r > 0).mean()) * 100, 1),
        "avg_win": round(float(wins.mean()), 2) if len(wins) else 0, "avg_loss": round(float(losses.mean()), 2) if len(losses) else 0,
        "expectancy": round(float(r.mean()), 3), "total_r": round(float(r.sum()), 1),
        "profit_factor": round(float(wins.sum() / -losses.sum()), 2) if losses.sum() < 0 else None,
        "max_dd": round(dd, 1), "max_loss_streak": int(best),
        "gross_expectancy": round(gross, 3), "cost_r": round(gross - float(r.mean()), 3),
    }


def summarize(trades, bh, symbols, days, split_ts, P):
    first = [x for x in trades if x["t_in"] < split_ts]
    last = [x for x in trades if x["t_in"] >= split_ts]
    allm, m1, m2 = metrics(trades), metrics(first), metrics(last)
    bucket = lambda x: "<50" if abs(x["score"]) < 50 else "50-60" if abs(x["score"]) < 60 else "60+"
    by = lambda keyf: {k: metrics([x for x in trades if keyf(x) == k]) for k in sorted({keyf(x) for x in trades})}
    curve, cum = [], 0.0
    for x in sorted(trades, key=lambda x: x["t_out"]):
        cum += x["r"]
        curve.append([x["t_out"], round(cum, 2)])
    step = max(1, len(curve) // 200)
    exits = {}
    for x in trades:
        exits[x["reason"]] = exits.get(x["reason"], 0) + 1

    if allm["n"] < 30:
        verdict = f"Yalnızca {allm['n']} işlem oluştu. Bu kadar az işlemle sonuçlar istatistiksel olarak anlamlı sayılmaz."
    elif allm["expectancy"] <= 0:
        verdict = "Ücretler dahil işlem başına beklenti sıfırın altında: bu haliyle strateji para kaybettirmiş."
    elif m2["n"] and m2["expectancy"] <= 0:
        verdict = "Genel sonuç pozitif ama son dönemde beklenti pozitif değil: strateji tutarlı görünmüyor."
    elif allm["ci_lo"] is not None and allm["ci_lo"] <= 0:
        verdict = (f"Beklenti pozitif ama %95 güven aralığı ({allm['ci_lo']:+.3f}R … {allm['ci_hi']:+.3f}R) sıfırı kapsıyor: "
                   "sonuç şans eseri olabilir. Ayrıca bu test bugünün popüler coinleriyle yapıldığı için iyimserdir; Güvenilirlik testine bak.")
    else:
        verdict = "Ücretler dahil iki dönemde de beklenti pozitif. Yine de geçmiş sonuç geleceği garanti etmez; gerçek paradan önce sanal işlemle teyit et."
    return {
        "generated": datetime.now(timezone.utc).isoformat(), "days": days, "symbols": symbols,
        "params": {"fee_pct": C.BT_FEE_PCT, "slippage_pct": C.BT_SLIPPAGE_PCT, "days": days, **P},
        "split_ts": int(split_ts), "overall": allm, "first": m1, "last": m2, "verdict": verdict,
        "by_dir": by(lambda x: x["dir"]), "by_score": by(bucket), "by_symbol": by(lambda x: x["symbol"]),
        "buy_hold": bh, "exits": exits, "curve": curve[::step] + ([curve[-1]] if curve and (len(curve) - 1) % step else []),
    }


def run(source, n_symbols, days, progress=None, params=None):
    P = {"min_score": C.MIN_SCORE, "stop_atr": C.STOP_ATR, "min_adx": C.MIN_ADX, "stop_snap": C.STOP_SNAP,
         "n_symbols": n_symbols, "new_only": 0, "max_hold_h": C.BT_MAX_HOLD_H, "cost_mult": 1.0, **(params or {})}
    syms = _symbols(source, int(P["n_symbols"]))
    if P["new_only"]:
        syms = [x for x in syms if x not in C.BT_BASE_UNIVERSE]
        if not syms:
            raise RuntimeError("Hariç tutma sonrası coin kalmadı. Coin sayısını artır.")
    trades, bh, starts, errors = [], {}, [], []
    for i, sym in enumerate(syms):
        try:
            t, b, t0 = backtest_symbol(sym, load(source, sym, days), days, P)
            trades += t
            bh[sym] = round(b, 1)
            starts.append(t0)
        except Exception as e:
            errors.append(f"{sym}: {e}")
        if progress:
            progress(i + 1, len(syms))
    if not starts:
        raise RuntimeError("Hiçbir coin için veri alınamadı. " + "; ".join(errors[:3]))
    t0, t1 = min(starts), max(x["t_out"] for x in trades) if trades else max(starts)
    res = summarize(trades, bh, [s for s in syms if s in bh], days, t0 + 0.6 * (t1 - t0), P)
    res["errors"] = errors[:10]
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--symbols", type=int, default=C.BT_SYMBOLS)
    ap.add_argument("--days", type=int, default=C.BT_DAYS)
    a = ap.parse_args()
    from datasource import BinanceSource, DemoSource
    res = run(DemoSource() if a.demo else BinanceSource(), a.symbols, a.days, lambda i, n: print(f"  {i}/{n}", flush=True))
    json.dump(res, open("backtest_results.json", "w"))
    print(json.dumps({k: res[k] for k in ("overall", "first", "last", "verdict")}, indent=1, ensure_ascii=False))
