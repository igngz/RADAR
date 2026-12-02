"""BTC trend kuralının sanal (kâğıt üzerinde) takibi. Gerçek emir göndermez.

Kural: BTC'nin son KAPANMIŞ günlük mumu 200 günlük EMA'nın üstündeyse BTC tutulur, altındaysa nakitte kalınır.
Karar her yeni günlük mum kapanışında (00:00 UTC) bir kez verilir; işlem o anki fiyattan yapılır.
Alım ve satımda ücret + kayma düşülür (config: BT_FEE_PCT + BT_SLIPPAGE_PCT, yön başına).

Durum ayrı bir dosyada (trend_state.json) tutulur; diğer sanal işlem sekmesindeki pozisyonlara dokunmaz.
"""
import json
import os
from datetime import datetime, timezone

import config as C
from indicators import ema

SYMBOL = "BTC/USDT"
EMA_N = 200
DAY = 86400000


def _now():
    return datetime.now(timezone.utc).isoformat()


def new_state(equity=1000.0):
    return {"active": False, "started": None, "equity0": float(equity), "cash": float(equity), "qty": 0.0,
            "pos": None, "last_day": None, "trades": [], "events": [], "curve": [],
            "bh_price": None, "mark": None, "mark_t": None, "close": None, "ema": None, "chart": None}


def load(path):
    try:
        st = json.loads(path.read_text(encoding="utf-8"))
        for k, v in new_state().items():
            st.setdefault(k, v)
        return st
    except (OSError, ValueError):
        return new_state()


def save(path, st):
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f)
    os.replace(tmp, path)


def _cost():
    return (C.BT_FEE_PCT + C.BT_SLIPPAGE_PCT) / 100


def _event(st, text):
    st["events"].append({"t": _now(), "text": text})
    st["events"] = st["events"][-60:]


def equity(st, price=None):
    price = price or st["mark"] or 0
    return st["cash"] + st["qty"] * price


def _buy(st, price, ts):
    st["qty"] = st["cash"] * (1 - _cost()) / price
    st["pos"] = {"entry": price, "entry_ts": ts, "cost_basis": st["cash"]}
    st["cash"] = 0.0
    _event(st, f"AL: BTC {price:,.0f} $ (BTC günlük kapanışı EMA200'ün üstünde). Pozisyon {st['qty']:.6f} BTC")


def _sell(st, price, ts):
    p = st["pos"]
    st["cash"] = st["qty"] * price * (1 - _cost())
    pnl = st["cash"] - p["cost_basis"]
    st["trades"].append({"entry_ts": p["entry_ts"], "exit_ts": ts, "entry": p["entry"], "exit": price,
                         "pnl_usd": round(pnl, 2), "pnl_pct": round(pnl / p["cost_basis"] * 100, 2),
                         "days": round((ts - p["entry_ts"]) / DAY, 1)})
    st["qty"], st["pos"] = 0.0, None
    _event(st, f"SAT: BTC {price:,.0f} $ (BTC günlük kapanışı EMA200'ün altında). Sonuç {pnl:+,.2f} $; nakit {st['cash']:,.2f} $")


def tick(st, df):
    """df: BTC günlük mumları (son satır oluşmakta olan mum). Yeni bir günlük kapanış varsa kararı uygular."""
    closed = df.iloc[:-1]
    if len(closed) < EMA_N + 5:
        raise ValueError("EMA200 için yeterli günlük veri yok")
    price, now_ts = float(df["close"].iloc[-1]), int(df["ts"].iloc[-1])
    e = ema(closed["close"], EMA_N)
    c, ev, day_ts = float(closed["close"].iloc[-1]), float(e.iloc[-1]), int(closed["ts"].iloc[-1])
    st.update(mark=price, mark_t=_now(), close=c, ema=ev)
    tail = closed.tail(365)
    st["chart"] = {"ts": [int(x) for x in tail["ts"]], "close": [round(float(x), 2) for x in tail["close"]],
                   "ema": [round(float(x), 2) for x in e.tail(365)]}
    if not st["active"] or st["last_day"] == day_ts:
        return
    st["last_day"] = day_ts                                   # bu günlük kapanış için karar verildi
    if st["bh_price"] is None:
        st["bh_price"] = price                                # karşılaştırma: başlangıçta BTC alıp tutmak
    if c > ev and st["qty"] == 0:
        _buy(st, price, now_ts)
    elif c <= ev and st["qty"] > 0:
        _sell(st, price, now_ts)
    st["curve"].append([now_ts, round(equity(st, price), 2), round(st["equity0"] * price / st["bh_price"] * (1 - _cost()), 2)])
    st["curve"] = st["curve"][-2000:]


def set_active(st, on):
    st["active"] = bool(on)
    if on and not st["started"]:
        st["started"] = _now()
    if on:
        st["last_day"] = None                                 # başlatınca kural hemen bir kez uygulanır
    _event(st, "BTC trend takibi başlatıldı" if on else "Takip durduruldu (varsa BTC pozisyonu olduğu gibi kalır, yeni karar verilmez)")


def set_equity(st, equity0):
    if st["trades"] or st["qty"] > 0 or st["started"]:
        _event(st, "Başlangıç bakiyesi değişmedi (takip başlamış; değiştirmek için sıfırla)")
        return
    if equity0 and equity0 >= 10:
        st["equity0"] = st["cash"] = float(equity0)
        _event(st, f"Başlangıç bakiyesi {equity0:,.0f} $")


def summary(st):
    price = st["mark"]
    eq = equity(st, price) if price else st["cash"]
    bh = st["equity0"] * price / st["bh_price"] * (1 - _cost()) if price and st["bh_price"] else None
    unreal = None
    if st["pos"] and price:
        unreal = st["qty"] * price * (1 - _cost()) - st["pos"]["cost_basis"]
    return {**{k: st[k] for k in ("active", "started", "equity0", "cash", "qty", "pos", "mark", "mark_t", "close", "ema", "chart", "curve")},
            "trades": st["trades"][::-1], "events": st["events"][-20:][::-1], "equity": round(eq, 2),
            "pnl": round(eq - st["equity0"], 2), "pnl_pct": round((eq / st["equity0"] - 1) * 100, 2),
            "bh_equity": None if bh is None else round(bh, 2), "unreal": None if unreal is None else round(unreal, 2),
            "regime": None if st["close"] is None else ("UP" if st["close"] > st["ema"] else "DOWN"),
            "dist_pct": None if st["close"] is None else round((st["close"] / st["ema"] - 1) * 100, 2),
            "fee_pct": C.BT_FEE_PCT, "slippage_pct": C.BT_SLIPPAGE_PCT}
