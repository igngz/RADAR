"""Sanal işlem (paper trading): canlı sinyalleri KÂĞIT ÜZERİNDE açar, backtest'teki kurallarla yönetir.
Gerçek emir göndermez.

Kurallar backtest ile aynıdır:
- Sinyal yalnızca yeni bir 4 saatlik mum kapandığında, o ana kadar KAPANMIŞ mumlarla hesaplanır.
- Giriş: 4s kapanışının hemen ardından açılan 1 saatlik mumun açılış fiyatı. Sinyal bir saatten geç yakalanırsa atlanır.
- TP1'de yarım pozisyon kapanır, stop girişe çekilir; kalan TP2'ye ya da girişe dönüşe kadar taşınır.
- Aynı mumda stop ve hedef görülürse stop önce sayılır. Ücret + kayma her işlemden düşülür.
- Bir coinde aynı anda en fazla tek pozisyon. Tutuş süresi sınırı aşılırsa piyasa fiyatından kapanır.
"""
import json
import os
from datetime import datetime, timezone

import numpy as np

import config as C
from backtest import new_pos, advance, metrics
from signals import analyze_symbol

HOUR = 3600000
FOUR_H = 4 * HOUR


def new_state(params=None):
    return {"active": False, "started": None, "params": dict(params or C.PAPER_PARAMS),
            "open": [], "closed": [], "last_eval": {}, "events": [],
            "equity0": 1000.0, "risk_pct": float(C.RISK_PER_TRADE_PCT),
            "size_mode": "risk", "lev": float(C.MAX_LEVERAGE), "margin_pct": 100.0}


def load(path):
    try:
        st = json.loads(path.read_text(encoding="utf-8"))
        for k, v in new_state().items():
            st.setdefault(k, v)
        for p in st["open"]:                      # eski sürümde açılmış pozisyonlar: o günkü hesap ve riskle
            p.setdefault("risk_usd", round(st["equity0"] * st["risk_pct"] / 100, 2))
        return st
    except (OSError, ValueError):
        return new_state()


def save(path, st):
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f)
    os.replace(tmp, path)


def balance(st):
    """Kapanmış işlemlerin kâr/zararı eklenmiş güncel bakiye."""
    return st["equity0"] + sum(t.get("pnl_usd", 0.0) for t in st["closed"])


MM = 0.005   # bakım marjini varsayımı (likidasyon hesabı)


def _sizing(st, bal, stop_frac):
    """(risk_usd, pozisyon büyüklüğü, teminat). 'risk': stopta kaybedilecek tutar sabit; 'lev': teminat payı x kaldıraç."""
    lev = float(st["lev"])
    if st["size_mode"] == "lev":
        margin = bal * st["margin_pct"] / 100
        notional = margin * lev
    else:
        notional = min(bal * st["risk_pct"] / 100 / stop_frac, bal * lev)
        margin = notional / lev
    return round(notional * stop_frac, 2), round(notional, 2), round(margin, 2)


def _now():
    return datetime.now(timezone.utc).isoformat()


def _event(st, text):
    st["events"].append({"t": _now(), "text": text})
    st["events"] = st["events"][-60:]


def _finish(st, p, exit_ts, reason):
    P = st["params"]
    cost = 2 * (C.BT_FEE_PCT + C.BT_SLIPPAGE_PCT) / 100 * float(P.get("cost_mult", 1.0))
    stop_frac = p["risk"] / p["entry"]
    net = p["real"] - cost / stop_frac
    risk_usd = p.get("risk_usd") or round(balance(st) * st["risk_pct"] / 100, 2)
    margin = p.get("margin_usd") or risk_usd / stop_frac / float(st["lev"])
    pnl = round(net * risk_usd, 2)
    liq = pnl < -margin                           # stop, likidasyon fiyatının ötesindeyse teminatın tamamı gider
    if liq:
        pnl, reason = round(-margin, 2), reason + " (likidasyon)"
    tr = {"symbol": p["symbol"], "dir": p["dir"], "score": p["score"], "t_in": p["entry_ts"], "t_out": int(exit_ts),
          "r": round(net, 3), "r_gross": round(p["real"], 3), "reason": reason,
          "hours": int((exit_ts - p["entry_ts"]) // HOUR), "stop_pct": round(stop_frac * 100, 2),
          "risk_usd": risk_usd, "pnl_usd": pnl, "margin_usd": round(margin, 2), "liquidated": liq}
    st["closed"].append(tr)
    st["open"] = [x for x in st["open"] if x is not p]
    _event(st, f"{p['symbol']} {p['dir']} kapandı: {reason}, {net:+.2f}R ({'+' if pnl >= 0 else '-'}${abs(pnl):.2f}); bakiye ${balance(st):,.2f}")
    return tr


def _manage(st, p, rows):
    """rows: kapanmış 1 saatlik mumlar [(ts, open, high, low, close)], eskiden yeniye. True dönerse pozisyon kapandı."""
    max_hold = int(st["params"]["max_hold_h"])
    for ts, o, h, l, c in rows:
        if ts <= p["last_ts"]:
            continue
        k = int((ts - p["entry_ts"]) // HOUR)
        if k < 0:
            continue
        was_tp1 = p["tp1_done"]
        advance(p, l, h)
        p["last_ts"] = int(ts)
        if p["tp1_done"] and not was_tp1:
            _event(st, f"{p['symbol']}: TP1 alındı, stop girişe çekildi")
        if p["closed"]:
            _finish(st, p, ts, p["reason"])
            return True
        if k >= max_hold:
            p["real"] += p["rem"] * p["s"] * (c - p["entry"]) / p["risk"]
            p["rem"], p["closed"], p["reason"] = 0, True, "Zaman aşımı"
            _finish(st, p, ts, "Zaman aşımı")
            return True
    return False


def _rows(df1h):
    return list(zip(df1h["ts"].astype("int64"), df1h["open"].astype(float), df1h["high"].astype(float),
                    df1h["low"].astype(float), df1h["close"].astype(float)))


def _open_pos(st, sym):
    return next((p for p in st["open"] if p["symbol"] == sym), None)


def tick_symbol(st, info, dfs, live):
    """Bir coin için: açık pozisyonu yönet, sonra (uygunsa) yeni sinyal ara.
    dfs: kapanmış mumlar; live: oluşmakta olan 1 saatlik mum {"ts","open"}."""
    sym = info["symbol"]
    p = _open_pos(st, sym)
    if p is not None:
        p["mark"] = float(info["price"]) if info.get("price") else p.get("mark")
        _manage(st, p, _rows(dfs["1h"]))
        p = _open_pos(st, sym)
    if p is not None or not st["active"] or live is None or "4h" not in dfs or not len(dfs["4h"]):
        return None
    last4 = int(dfs["4h"]["ts"].iloc[-1])
    if st["last_eval"].get(sym) == last4:
        return None                              # bu 4s mum için zaten bakıldı
    st["last_eval"][sym] = last4
    if int(live["ts"]) != last4 + FOUR_H:
        return None                              # sinyal bir saatten geç yakalandı: atla
    P = st["params"]
    res = analyze_symbol(info, dfs, P)
    if not res or res["direction"] == "NEUTRAL" or not res["plan"]:
        return None
    plan = res["plan"]
    if plan["rr1"] < 1 or plan["stop_pct"] < C.MIN_STOP_PCT:
        return None
    s = 1 if res["direction"] == "LONG" else -1
    entry = float(live["open"])
    risk = s * (entry - plan["stop"])
    if risk <= 0 or s * (plan["tp1"] - entry) <= 0:
        return None
    bal = balance(st)
    if bal <= 1:
        return None                              # bakiye bitti
    risk_usd, notional, margin = _sizing(st, bal, risk / entry)
    if risk_usd <= 0:
        return None
    pos = new_pos(s, entry, plan, risk)
    pos.update(risk_usd=risk_usd, notional=notional, margin_usd=margin, lev=float(st["lev"]), symbol=sym, dir=res["direction"], score=round(res["score"], 1), entry_ts=int(live["ts"]),
               last_ts=int(live["ts"]) - HOUR, stop0=plan["stop"], mark=entry, opened=_now())
    st["open"].append(pos)
    _event(st, f"{sym} {res['direction']} açıldı (büyüklük ${notional:,.0f}, teminat ${margin:,.0f} {st["lev"]:g}x, stopta kayıp ${risk_usd:.2f}): giriş {entry:.6g}, stop {plan['stop']:.6g}, TP1 {plan['tp1']:.6g}, TP2 {plan['tp2']:.6g}")
    return pos


def manage_missing(st, source, scanned):
    """Taramadan çıkmış (hacim sıralamasında düşmüş) coinlerdeki açık pozisyonları yine de yönetir."""
    for p in list(st["open"]):
        if p["symbol"] in scanned:
            continue
        try:
            df = source.ohlcv(p["symbol"], "1h")
            _manage(st, p, _rows(df.iloc[:-1]))
        except Exception as e:
            _event(st, f"{p['symbol']}: veri alınamadı ({e})")


def set_config(st, equity=None, risk_pct=None, size_mode=None, lev=None, margin_pct=None):
    """Büyüklük ayarları yalnız yeni açılacak pozisyonlara uygulanır. Başlangıç bakiyesi yalnız hiç işlem yokken değişir."""
    msg = []
    if size_mode in ("risk", "lev"):
        st["size_mode"] = size_mode
        msg.append("büyüklük: " + ("kaldıraç bazlı" if size_mode == "lev" else "risk bazlı"))
    if lev is not None and 1 <= lev <= 20:
        st["lev"] = float(lev)
        msg.append(f"kaldıraç {lev:g}x")
    if margin_pct is not None and 1 <= margin_pct <= 100:
        st["margin_pct"] = float(margin_pct)
        msg.append(f"pozisyon başına teminat %{margin_pct:g}")
    if risk_pct is not None and 0.1 <= risk_pct <= 5:
        st["risk_pct"] = float(risk_pct)
        msg.append(f"risk %{risk_pct:g}")
    if equity is not None and equity >= 10:
        if st["closed"] or st["open"]:
            msg.append("başlangıç bakiyesi değişmedi (işlem geçmişi var; değiştirmek için sıfırla)")
        else:
            st["equity0"] = float(equity)
            msg.append(f"başlangıç bakiyesi ${equity:,.0f}")
    if msg:
        _event(st, "Ayar: " + ", ".join(msg))


def set_active(st, on):
    st["active"] = bool(on)
    if on and not st["started"]:
        st["started"] = _now()
    _event(st, "Sanal işlem başlatıldı" if on else "Yeni işlem açma durduruldu (açık pozisyonlar yönetilmeye devam eder)")


def summary(st):
    P = st["params"]
    cost = 2 * (C.BT_FEE_PCT + C.BT_SLIPPAGE_PCT) / 100 * float(P.get("cost_mult", 1.0))
    opens = []
    for p in st["open"]:
        mark = p.get("mark") or p["entry"]
        stop_frac = p["risk"] / p["entry"]
        unreal = p["real"] + p["rem"] * p["s"] * (mark - p["entry"]) / p["risk"] - cost / stop_frac
        ru = p.get("risk_usd") or 0.0
        notional = p.get("notional") or ru / stop_frac
        margin = p.get("margin_usd") or notional / float(st["lev"])
        opens.append({k: p[k] for k in ("symbol", "dir", "score", "entry", "stop", "stop0", "tp1", "tp2", "tp1_done", "entry_ts", "opened")}
                     | {"mark": mark, "unreal_r": round(unreal, 2), "rem": p["rem"], "risk_usd": ru,
                        "notional": round(notional, 2), "margin_usd": round(margin, 2), "lev": p.get("lev") or st["lev"],
                        "unreal_usd": round(max(unreal * ru, -margin), 2)})
    tr = st["closed"]
    m = metrics(tr) if tr else {"n": 0}
    se = None
    if len(tr) >= 2:
        r = np.array([x["r"] for x in tr])
        se = round(float(r.std(ddof=1) / np.sqrt(len(r))), 3)
    bal = balance(st)
    unreal_usd = sum(o["unreal_usd"] for o in opens)
    return {"active": st["active"], "started": st["started"], "params": P, "open": opens,
            "equity0": st["equity0"], "risk_pct": st["risk_pct"], "balance": round(bal, 2),
            "unreal_usd": round(unreal_usd, 2), "equity_now": round(bal + unreal_usd, 2),
            "next_risk_usd": round(bal * st["risk_pct"] / 100, 2),
            "size_mode": st["size_mode"], "lev": st["lev"], "margin_pct": st["margin_pct"],
            "next_margin_usd": round(bal * st["margin_pct"] / 100, 2), "next_notional_usd": round(bal * st["margin_pct"] / 100 * st["lev"], 2),
            "exposure_usd": round(sum(o["notional"] for o in opens), 2), "margin_used_usd": round(sum(o["margin_usd"] for o in opens), 2),
            "closed": tr[-100:][::-1], "metrics": m, "se": se, "events": st["events"][-15:][::-1],
            "total_closed": len(tr)}
