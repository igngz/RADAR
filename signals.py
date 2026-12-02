"""Çok zaman dilimli skor, destek/direnç ve işlem planı hesapları."""
import numpy as np
import pandas as pd

import config as C
from indicators import ema, rsi, macd, atr, adx


def _v(s):
    x = s.iloc[-1]
    return None if pd.isna(x) else float(x)


def _sign(x):
    return 1 if x > 0 else -1 if x < 0 else 0


def _f(x):
    return None if x != x else float(x)   # NaN -> None


def tf_precompute(df):
    """Göstergeleri tüm seri için bir kez hesaplar (hepsi geçmişe bakan, nedensel göstergelerdir)."""
    c = df["close"]
    _, _, hist = macd(c)
    a, pdi, mdi = adx(df)
    return {
        "close": c.to_numpy(float), "open": df["open"].to_numpy(float), "hist": hist.to_numpy(float),
        "e20": ema(c, 20).to_numpy(float), "e50": ema(c, 50).to_numpy(float), "e200": ema(c, 200).to_numpy(float),
        "rsi": rsi(c).to_numpy(float), "adx": a.to_numpy(float), "pdi": pdi.to_numpy(float), "mdi": mdi.to_numpy(float),
        "atr": atr(df).to_numpy(float), "vr": (df["volume"] / df["volume"].rolling(20).mean()).to_numpy(float),
    }


def tf_score_at(p, n):
    """İlk n kapanmış muma bakarak -100..+100 arası skor ve gösterge değerleri."""
    if n < C.MIN_CANDLES:
        return None
    i = n - 1
    price = float(p["close"][i])
    e20, e50, e200 = _f(p["e20"][i]), _f(p["e50"][i]), _f(p["e200"][i])

    # 1) Trend (EMA dizilimi) — ağırlık 35
    checks = []
    if e20 is not None:
        checks.append(_sign(price - e20))
    if e20 is not None and e50 is not None:
        checks.append(_sign(e20 - e50))
    if e50 is not None and e200 is not None:
        checks += [_sign(e50 - e200), _sign(price - e200)]
    trend = float(np.mean(checks)) if checks else 0.0

    # 2) MACD histogramı: yön + ivme — ağırlık 20
    h, hp = _f(p["hist"][i]), _f(p["hist"][i - 1])
    m = 0.0
    if h is not None:
        m = 0.5 * _sign(h) + (0.5 * (1 if h > hp else -1) if hp is not None else 0)

    # 3) RSI momentumu; aşırı bölgelerde ters yönde uyarı — ağırlık 20
    r = _f(p["rsi"][i])
    rs = 0.0
    if r is not None:
        rs = max(-1.0, min(1.0, (r - 50) / 20))
        if r > 78:
            rs = -0.3
        elif r < 22:
            rs = 0.3

    # 4) ADX / DI: trendin gücü ve yönü — ağırlık 15
    av, pv, mv = _f(p["adx"][i]), _f(p["pdi"][i]), _f(p["mdi"][i])
    ad = min(av / 40, 1.0) * _sign(pv - mv) if None not in (av, pv, mv) else 0.0

    # 5) Hacim teyidi: ortalamanın üzerindeki hacimle gelen mum yönü — ağırlık 10
    vr = _f(p["vr"][i])
    vs = _sign(p["close"][i] - p["open"][i]) * min(max((vr if vr is not None else 1.0) - 1, 0), 1)

    score = 35 * trend + 20 * m + 20 * rs + 15 * ad + 10 * vs
    return {
        "score": round(score, 1), "price": price, "rsi": r, "macd_hist": h, "adx": av,
        "atr": _f(p["atr"][i]), "trend": round(trend, 2),
    }


def analyze_tf(df):
    if df is None or len(df) < C.MIN_CANDLES:
        return None
    return tf_score_at(tf_precompute(df), len(df))


def pivots(df, k):
    hi, lo, out = df["high"].values, df["low"].values, []
    for i in range(k, len(df) - k):
        if hi[i] == hi[i - k:i + k + 1].max():
            out.append(float(hi[i]))
        if lo[i] == lo[i - k:i + k + 1].min():
            out.append(float(lo[i]))
    return out


def sr_levels(price, dfs, tol=0.008):
    """4s ve günlük swing noktalarını kümeleyip fiyatın altındaki/üstündeki seviyeleri döndürür."""
    pts = []
    if dfs.get("4h") is not None:
        pts += pivots(dfs["4h"].tail(200), 4)
    if dfs.get("1d") is not None:
        pts += pivots(dfs["1d"].tail(200), 3) * 2   # günlük seviyeler iki kat ağırlıklı
    clusters = []
    for p in sorted(pts):
        if clusters and abs(p - np.mean(clusters[-1])) / np.mean(clusters[-1]) <= tol:
            clusters[-1].append(p)
        else:
            clusters.append([p])
    lv = [(float(np.mean(c)), len(c)) for c in clusters]
    sup = sorted([x for x in lv if x[0] < price * 0.998], key=lambda x: -x[0])[:3]
    res = sorted([x for x in lv if x[0] > price * 1.002], key=lambda x: x[0])[:3]
    return sup, res


def build_plan(direction, price, a, sup, res, stop_atr=None, snap=None):
    stop_atr = C.STOP_ATR if stop_atr is None else stop_atr
    snap = C.STOP_SNAP if snap is None else snap
    s = 1 if direction == "LONG" else -1
    opp = [x for x, _ in (sup if s == 1 else res)]          # stop tarafındaki seviyeler
    tgt = [x for x, _ in (res if s == 1 else sup)]          # hedef tarafındaki seviyeler
    stop = price - s * stop_atr * a
    near = [x for x in opp if 0.5 * a <= s * (price - x) <= 2 * stop_atr * a] if snap else []
    if near:
        stop = min(near, key=lambda x: s * (price - x)) - s * 0.25 * a   # en yakın seviyenin hemen ötesi
    risk = s * (price - stop)
    tgt = sorted(tgt, key=lambda x: s * (x - price))
    tp1 = next((t for t in tgt if s * (t - price) >= risk), None) or price + s * 1.5 * risk
    tp2 = next((t for t in tgt if s * (t - tp1) >= 0.5 * risk and s * (t - price) >= 2 * risk), None) or price + s * 3 * risk
    stop_pct = risk / price
    lev = max(1, min(C.MAX_LEVERAGE, int(0.25 / stop_pct)))   # stopta marjin kaybı ~%25'i geçmesin
    notional = C.RISK_PER_TRADE_PCT / stop_pct                # hesabın %'si olarak pozisyon büyüklüğü
    mode = (f"Spot önerilir; kaldıraç istersen en fazla {lev}x" if s == 1
            else f"Vadeli (short), en fazla {lev}x. Spot'ta short açılamaz")
    return {
        "entry": price, "stop": stop, "tp1": tp1, "tp2": tp2,
        "rr1": round(s * (tp1 - price) / risk, 2), "rr2": round(s * (tp2 - price) / risk, 2),
        "stop_pct": round(stop_pct * 100, 2), "leverage": lev, "mode": mode,
        "size_pct": round(min(notional, 100 * lev), 1),
        "management": "TP1'de pozisyonun yarısını kapat, stopu giriş fiyatına çek; kalanı TP2'ye veya yeni stopa kadar taşı.",
    }


def decide(tfs, min_score=None, min_adx=None):
    """Zaman dilimi skorlarından toplam skor, yön ve uyum bilgisini üretir."""
    min_score = C.MIN_SCORE if min_score is None else min_score
    min_adx = C.MIN_ADX if min_adx is None else min_adx
    avail = {tf: v for tf, v in tfs.items() if v}
    if "4h" not in avail:
        return None
    wsum = sum(C.TF_WEIGHTS[tf] for tf in avail)
    score = sum(C.TF_WEIGHTS[tf] * v["score"] for tf, v in avail.items()) / wsum
    s4, s1d = avail["4h"]["score"], avail.get("1d", {"score": 0})["score"]
    direction = "NEUTRAL"
    if score >= min_score and s4 > 0 and s1d > 0:
        direction = "LONG"
    elif score <= -min_score and s4 < 0 and s1d < 0:
        direction = "SHORT"
    if direction != "NEUTRAL" and (avail["4h"]["adx"] or 0) < min_adx:
        direction = "NEUTRAL"          # yatay piyasa filtresi
    d = 1 if score > 0 else -1
    agree = sum(1 for v in avail.values() if _sign(v["score"]) == d)
    quality = "Güçlü" if abs(score) >= 60 and agree >= len(avail) - 1 else "Orta" if direction != "NEUTRAL" else "-"
    return {"score": score, "direction": direction, "agree": agree, "n": len(avail), "quality": quality, "avail": avail}


def analyze_symbol(info, dfs, params=None):
    p = params or {}
    tfs = {tf: analyze_tf(dfs.get(tf)) for tf in C.TIMEFRAMES}
    dec = decide(tfs, p.get("min_score"), p.get("min_adx"))
    if not dec:
        return None
    avail, score, direction = dec["avail"], dec["score"], dec["direction"]
    price = avail["4h"]["price"]
    confluence, quality = f"{dec['agree']}/{dec['n']}", dec["quality"]

    notes = []
    h1 = avail.get("1h")
    if direction == "LONG" and h1 and h1["rsi"] and h1["rsi"] > 70:
        notes.append("1s RSI yüksek: giriş için küçük bir geri çekilme beklenebilir.")
    if direction == "SHORT" and h1 and h1["rsi"] and h1["rsi"] < 30:
        notes.append("1s RSI düşük: giriş için küçük bir tepki yükselişi beklenebilir.")
    if direction != "NEUTRAL" and h1 and _sign(h1["score"]) != _sign(score):
        notes.append("1s zaman dilimi sinyale ters: giriş zamanlaması için teyit bekle.")
    if avail["4h"]["adx"] is not None and avail["4h"]["adx"] < 18:
        notes.append("4s ADX düşük: piyasa yatay olabilir, trend sinyalleri yanıltabilir.")
    if "1d" not in avail:
        notes.append("Günlük veri yetersiz (yeni coin olabilir).")

    sup, res = sr_levels(price, dfs)
    plan = None
    if direction != "NEUTRAL" and avail["4h"]["atr"]:
        plan = build_plan(direction, price, avail["4h"]["atr"], sup, res, p.get("stop_atr"), p.get("stop_snap"))
        if plan["rr1"] < 1:
            notes.append("Risk/ödül yetersiz, bu sinyali atla.")
        if plan["stop_pct"] < C.MIN_STOP_PCT:
            notes.append(f"Stop mesafesi çok dar (%{plan['stop_pct']}): ücretler kârı yer, bu sinyali atla.")
    return {
        **info, "score": round(score, 1), "direction": direction, "quality": quality,
        "confluence": confluence, "tfs": tfs, "notes": notes, "plan": plan,
        "supports": [{"price": p, "touches": t} for p, t in sup],
        "resistances": [{"price": p, "touches": t} for p, t in res],
        "spark": [float(x) for x in dfs["4h"]["close"].tail(80)],
    }
