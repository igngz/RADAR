"""Scalp sanal işlem: tek coin, kısa vadeli mumlar, bakiyenin büyük kısmı teminat, kaldıraçlı. Gerçek emir göndermez.

Giriş kuralı (seçilen zaman diliminin KAPANMIŞ mumuyla, kapanıştan hemen sonra o anki fiyattan):
  LONG : EMA9, EMA21'i yukarı keser + kapanış EMA50'nin üstünde + RSI(14) 50-70 arası
  SHORT: EMA9, EMA21'i aşağı keser + kapanış EMA50'nin altında + RSI(14) 30-50 arası
Boyutlama:
  teminat = bakiye x teminat %, büyüklük = teminat x kaldıraç
  stop uzaklığı = risk % / (teminat % x kaldıraç)  -> stop olursa bakiyenin yaklaşık risk %'si kaybedilir (+ ücret)
  hedef (TP) uzaklığı = stop uzaklığı x R katı
  Stop likidasyon seviyesine çok yakınsa likidasyonun önüne çekilir.
Çıkış: TP, stop ya da likidasyon (aynı anda görülürse kötümser sıra: likidasyon, stop, TP). Elle kapatma da var.
Günlük kayıp sınırı: o günkü (UTC) zarar sınırı aşılırsa gün sonuna kadar yeni işlem açılmaz.
Durum scalp_state.json'da; diğer sekmelerin dosyalarına dokunmaz.
"""
import json
import os
from datetime import datetime, timezone

import numpy as np

import config as C
from backtest import significance
from indicators import ema, rsi

MM = 0.005
TF_MS = {"1m": 60000, "3m": 180000, "5m": 300000, "15m": 900000}
DEFAULTS = {"symbol": "BTC/USDT", "tf": "5m", "lev": 5.0, "margin_pct": 90.0, "risk_pct": 2.0, "rr": 1.5,
            "side": "both", "daily_loss_pct": 6.0, "entry": "cross", "be_pct": 50.0, "auto": False}


def _now():
    return datetime.now(timezone.utc).isoformat()


def _fee():
    return (C.FUT_FEE_PCT + C.FUT_SLIPPAGE_PCT) / 100


def new_state(equity=1000.0, cfg=None):
    return {"active": False, "started": None, "cfg": dict(cfg or DEFAULTS), "equity0": float(equity), "balance": float(equity),
            "pos": None, "trades": [], "events": [], "last_bar": None, "mark": None, "mark_t": None, "ind": None,
            "day": None, "day_start": float(equity), "halted_day": None, "candles": None, "bt": None,
            "auto_bar": None, "auto_last": None}


def load(path):
    try:
        st = json.loads(path.read_text(encoding="utf-8"))
        for k, v in new_state().items():
            st.setdefault(k, v)
        for k, v in DEFAULTS.items():
            st["cfg"].setdefault(k, v)
        return st
    except (OSError, ValueError):
        return new_state()


def save(path, st):
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f)
    os.replace(tmp, path)


def _event(st, text):
    st["events"].append({"t": _now(), "text": text})
    st["events"] = st["events"][-80:]


def sizing(cfg):
    """Fiyat oranı olarak stop ve TP uzaklığı, likidasyon uzaklığı ve stopun likidasyon yüzünden kısılıp kısılmadığı."""
    lev, mp = float(cfg["lev"]), float(cfg["margin_pct"]) / 100
    stop = float(cfg["risk_pct"]) / 100 / (mp * lev)
    liq = 1 / lev - MM
    clipped = stop > 0.8 * liq
    stop = min(stop, 0.8 * liq)
    return {"stop": stop, "tp": stop * float(cfg["rr"]), "liq": liq, "clipped": clipped,
            "cost_pct_bal": round(2 * _fee() * mp * lev * 100, 3)}   # gidiş-dönüş ücret+kayma, bakiyenin %'si


def indicators(close):
    return ema(close, 9).to_numpy(float), ema(close, 21).to_numpy(float), ema(close, 50).to_numpy(float), rsi(close).to_numpy(float)


def signal_at(e9, e21, e50, r, c, i, side, mode="cross"):
    """i. KAPANMIŞ mumda giriş sinyali: +1 / -1 / 0.
    mode "cross": EMA9 EMA21'i o mumda kesmeli. mode "trend": EMA9 EMA21'in üstünde/altında olması yeter
    (koşullar sağlandığı sürece her kapanışta giriş; bir işlem kapanınca hemen yenisi açılabilir)."""
    if i < 1 or np.isnan(e50[i]) or np.isnan(r[i]) or np.isnan(e21[i - 1]):
        return 0
    up_ok = e9[i] > e21[i] and (mode == "trend" or e9[i - 1] <= e21[i - 1])
    dn_ok = e9[i] < e21[i] and (mode == "trend" or e9[i - 1] >= e21[i - 1])
    if side != "short" and up_ok and c[i] > e50[i] and 50 <= r[i] <= 70:
        return 1
    if side != "long" and dn_ok and c[i] < e50[i] and 30 <= r[i] <= 50:
        return -1
    return 0


def open_pos(bal, cfg, s, price, ts):
    z = sizing(cfg)
    margin = bal * float(cfg["margin_pct"]) / 100
    notional = margin * float(cfg["lev"])
    return {"s": s, "dir": "LONG" if s == 1 else "SHORT", "entry": price, "qty": notional / price, "notional": notional,
            "margin": margin, "stop": price * (1 - s * z["stop"]), "tp": price * (1 + s * z["tp"]),
            "liq": price * (1 - s * z["liq"]), "entry_ts": int(ts), "bal_before": bal, "risk_usd": bal * float(cfg["risk_pct"]) / 100,
            "stop0": price * (1 - s * z["stop"]), "be_pct": float(cfg.get("be_pct", 0)), "be_done": False}


def update_be(p, lo, hi):
    """Girişe stop çekme: fiyat hedef yolunun be_pct %'sine ulaşınca stop, ücretleri karşılayan giriş seviyesine çekilir.
    Mumun çıkış kontrolünden SONRA çağrılır; yeni stop sonraki mumlardan itibaren geçerlidir. Çekildiyse True."""
    if p.get("be_done") or not p.get("be_pct"):
        return False
    s, entry = p["s"], p["entry"]
    trig = entry + (p["tp"] - entry) * p["be_pct"] / 100
    if not ((hi >= trig) if s == 1 else (lo <= trig)):
        return False
    be = entry * (1 + s * 2 * _fee())                         # bu fiyattan çıkışta giriş + çıkış ücreti karşılanır
    if s * (trig - be) <= 0:
        be = entry                                            # tetik ücret payından yakınsa tam giriş fiyatı
    if s * (be - p["stop"]) > 0:
        p["stop"] = be
    p["be_done"] = True
    return True


def close_pnl(p, price):
    """(net K/Z $, likidasyon mu). Ücret + kayma giriş ve çıkış büyüklüğü üzerinden."""
    pnl = p["s"] * p["qty"] * (price - p["entry"]) - _fee() * (p["notional"] + p["qty"] * price)
    if pnl <= -p["margin"]:
        return -p["margin"], True
    return pnl, False


def exit_check(p, lo, hi):
    """Bir mumun en düşük/en yüksek fiyatına göre çıkış: (fiyat, neden) ya da None. Kötümser sıra."""
    s = p["s"]
    if (lo <= p["liq"]) if s == 1 else (hi >= p["liq"]):
        return p["liq"], "Likidasyon"
    if (lo <= p["stop"]) if s == 1 else (hi >= p["stop"]):
        return p["stop"], "Girişe çekilen stop" if p.get("be_done") else "Stop"
    if (hi >= p["tp"]) if s == 1 else (lo <= p["tp"]):
        return p["tp"], "Kâr al (TP)"
    return None


def _trade(p, price, ts, reason):
    pnl, liq = close_pnl(p, price)
    if liq:
        reason = "Likidasyon"
    return {"dir": p["dir"], "entry": p["entry"], "exit": price, "entry_ts": p["entry_ts"], "exit_ts": int(ts),
            "pnl_usd": round(pnl, 2), "pnl_pct": round(pnl / p["bal_before"] * 100, 3),
            "r": round(pnl / p["risk_usd"], 3) if p["risk_usd"] else None, "reason": reason,
            "minutes": round((ts - p["entry_ts"]) / 60000, 1), "lev": None, "notional": round(p["notional"], 2)}


# ---------- Canlı sanal işlem ----------

def _close(st, price, ts, reason):
    p = st["pos"]
    tr = _trade(p, price, ts, reason)
    tr["lev"], tr["symbol"] = st["cfg"]["lev"], p.get("symbol") or st["cfg"]["symbol"]
    st["balance"] = round(st["balance"] + tr["pnl_usd"], 2)
    st["trades"].append(tr)
    st["trades"] = st["trades"][-500:]
    st["pos"] = None
    _event(st, f"{tr['symbol']} {tr['dir']} kapandı: {tr['reason']} @ {price:.6g}, {tr['pnl_usd']:+,.2f} $ "
               f"({tr['pnl_pct']:+.2f}% bakiye, {tr['minutes']:g} dk); bakiye {st['balance']:,.2f} $")


def tick(st, src):
    cfg, sym, tf = st["cfg"], st["cfg"]["symbol"], st["cfg"]["tf"]
    df = src.ohlcv(sym, tf)
    price, now_ts = float(df["close"].iloc[-1]), int(df["ts"].iloc[-1])
    st.update(mark=price, mark_t=_now())
    _roll_day(st)
    closed = df.iloc[:-1].reset_index(drop=True)
    c = closed["close"].to_numpy(float)
    e9, e21, e50, r = indicators(closed["close"])
    i = len(c) - 1
    f = lambda x: None if np.isnan(x) else round(float(x), 8)
    st["ind"] = {"ema9": f(e9[i]), "ema21": f(e21[i]), "ema50": f(e50[i]), "rsi": f(r[i]), "close": float(c[i]),
                 "bar_ts": int(closed["ts"].iloc[-1]), "signal": signal_at(e9, e21, e50, r, c, i, cfg["side"], cfg["entry"])}
    tail = df.tail(120)
    st["candles"] = [[int(x.ts), float(x.open), float(x.high), float(x.low), float(x.close)] for x in tail.itertuples()]

    p = st["pos"]
    if p is not None:                                         # çıkış: girişten sonraki 1 dk mumlarının uçları + anlık fiyat
        m1 = src.ohlcv(sym, "1m").tail(30)
        start = (p["entry_ts"] // 60000 + 1) * 60000
        hit = None
        for x in m1.itertuples():
            if x.ts >= start:
                hit = exit_check(p, float(x.low), float(x.high))
                if hit:
                    break
                if update_be(p, float(x.low), float(x.high)):
                    _event(st, f"{sym}: fiyat hedef yolunun %{p['be_pct']:g}'ine ulaştı, stop girişe çekildi ({p['stop']:.6g})")
        hit = hit or exit_check(p, price, price)
        if not hit and update_be(p, price, price):
            _event(st, f"{sym}: fiyat hedef yolunun %{p['be_pct']:g}'ine ulaştı, stop girişe çekildi ({p['stop']:.6g})")
        if hit:
            _close(st, hit[0], int(datetime.now(timezone.utc).timestamp() * 1000), hit[1])
        return

    bar = st["ind"]["bar_ts"]
    if cfg.get("auto"):
        return                                                # otomatik modda girişleri auto_scan/auto_apply yapar
    if st["last_bar"] is None or not st["active"]:
        st["last_bar"] = bar                                  # başlatınca eski bir kesişime girme: sonraki kapanışı bekle
        return
    if bar == st["last_bar"]:
        return
    st["last_bar"] = bar
    if not can_open(st):
        return
    s = signal_at(e9, e21, e50, r, c, i, cfg["side"], cfg["entry"])
    if s == 0:
        return
    _open(st, sym, s, price)


def _roll_day(st):
    today = datetime.now(timezone.utc).date().isoformat()
    if st["day"] != today:
        st["day"], st["day_start"] = today, st["balance"]
    return today


def can_open(st):
    """Günlük kayıp sınırı ve bakiye kontrolü."""
    today = _roll_day(st)
    if st["halted_day"] == today or st["balance"] < 1:
        return False
    if st["balance"] - st["day_start"] <= -st["day_start"] * float(st["cfg"]["daily_loss_pct"]) / 100:
        st["halted_day"] = today
        _event(st, f"Günlük kayıp sınırı (%{st['cfg']['daily_loss_pct']:g}) aşıldı: bugün (UTC) yeni işlem açılmayacak")
        return False
    return True


def _open(st, sym, s, price):
    cfg = st["cfg"]
    st["pos"] = p = open_pos(st["balance"], cfg, s, price, datetime.now(timezone.utc).timestamp() * 1000)
    p["symbol"] = sym
    _event(st, f"{sym} {p['dir']} açıldı @ {price:.6g}: büyüklük {p['notional']:,.0f} $ (teminat {p['margin']:,.0f} $, "
               f"{cfg['lev']:g}x), stop {p['stop']:.6g}, TP {p['tp']:.6g}, likidasyon {p['liq']:.6g}")


# ---------- Otomatik coin seçimi ----------

def _expected_bar(tf):
    """Son KAPANMIŞ mumun açılış zamanı."""
    ms = TF_MS[tf]
    return (int(datetime.now(timezone.utc).timestamp() * 1000) // ms - 1) * ms


def auto_due(st):
    """Otomatik modda yeni bir kapanış taranmalı mı (kapanıştan 3 sn sonra, her kapanışta bir kez)."""
    cfg = st["cfg"]
    if not (cfg.get("auto") and st["active"] and st["pos"] is None):
        return False
    bar = _expected_bar(cfg["tf"])
    if st.get("auto_bar") is None:
        st["auto_bar"] = bar                                  # başlatınca bayat sinyale girme: sonraki kapanışı bekle
        return False
    now = datetime.now(timezone.utc).timestamp() * 1000
    return bar != st["auto_bar"] and now - (bar + TF_MS[cfg["tf"]]) > 3000


def auto_scan(src, cfg, cands):
    """Adaylarda (hacme göre sıralı) son kapanmış mumda sinyal arar. Ağ çağrıları burada; kilit dışında çalıştırılır."""
    bar, hits, n, errs = _expected_bar(cfg["tf"]), [], 0, 0
    for sym in cands:
        try:
            df = src.ohlcv(sym, cfg["tf"], 200)
            closed = df.iloc[:-1].reset_index(drop=True)
            if len(closed) < 60 or int(closed["ts"].iloc[-1]) != bar:
                continue                                      # eksik ya da bayat veri
            n += 1
            if closed["high"].max() / closed["low"].min() - 1 < sizing(cfg)["tp"]:
                continue                                      # son 200 mumda hedef kadar bile hareket etmemiş (stabil coin vb.)
            c = closed["close"].to_numpy(float)
            e9, e21, e50, r = indicators(closed["close"])
            s = signal_at(e9, e21, e50, r, c, len(c) - 1, cfg["side"], cfg["entry"])
            if s:
                hits.append([sym, s, float(df["close"].iloc[-1])])
        except Exception:
            errs += 1
    return {"bar": bar, "t": _now(), "scanned": n, "errors": errs, "hits": hits}


def auto_apply(st, res):
    """Tarama sonucunu uygular: sinyal veren en yüksek hacimli coinde pozisyon açar."""
    st["auto_bar"] = res["bar"]
    st["auto_last"] = {"t": res["t"], "scanned": res["scanned"], "errors": res["errors"],
                       "hits": [[h[0], "LONG" if h[1] == 1 else "SHORT"] for h in res["hits"]], "picked": None}
    if st["pos"] is not None or not st["active"] or not res["hits"] or not can_open(st):
        return
    sym, s, price = res["hits"][0]
    if sym != st["cfg"]["symbol"]:
        st["cfg"]["symbol"], st["candles"], st["ind"], st["mark"], st["last_bar"] = sym, None, None, price, None
    st["auto_last"]["picked"] = sym
    others = ", ".join(h[0].replace("/USDT", "") for h in res["hits"][1:6])
    _event(st, f"Otomatik seçim: {res['scanned']} coin tarandı, {len(res['hits'])} coinde sinyal vardı; en yüksek hacimli "
               f"{sym.replace('/USDT', '')} seçildi" + (f" (diğerleri: {others})" if others else ""))
    _open(st, sym, s, price)


def set_active(st, on):
    st["active"] = bool(on)
    if on and not st["started"]:
        st["started"] = _now()
    st["last_bar"] = st["auto_bar"] = None
    _event(st, ("Scalp başlatıldı: bir sonraki mum kapanışından itibaren " +
                ("listedeki coinler taranır" if st["cfg"].get("auto") else "sinyal aranır")) if on
           else "Durduruldu (açık pozisyon varsa hedef/stopa kadar yönetilmeye devam eder)")


def set_config(st, body):
    cfg, msg = st["cfg"], []

    def num(k, lo, hi):
        try:
            v = float(body.get(k))
        except (TypeError, ValueError):
            return
        if lo <= v <= hi and v != float(cfg[k]):
            cfg[k] = v
            label = {"lev": "kaldıraç {}x", "margin_pct": "teminat %{}", "risk_pct": "risk %{}", "rr": "hedef {}R",
                     "daily_loss_pct": "günlük kayıp sınırı %{}", "be_pct": "girişe stop çekme %{}"}[k]
            msg.append("girişe stop çekme kapalı" if k == "be_pct" and v == 0 else label.format(f"{v:g}"))
    num("lev", 1, 50)
    num("margin_pct", 5, 100)
    num("risk_pct", 0.1, 20)
    num("rr", 0.3, 10)
    num("daily_loss_pct", 1, 100)
    num("be_pct", 0, 95)
    if body.get("tf") in TF_MS and body["tf"] != cfg["tf"]:
        cfg["tf"], st["last_bar"] = body["tf"], None
        msg.append(f"zaman dilimi {body['tf']}")
    if isinstance(body.get("auto"), bool) and body["auto"] != bool(cfg.get("auto")):
        cfg["auto"], st["auto_bar"] = body["auto"], None
        msg.append("coin seçimi: " + ("otomatik (her kapanışta liste taranır)" if body["auto"] else "elle"))
    if body.get("entry") in ("cross", "trend") and body["entry"] != cfg["entry"]:
        cfg["entry"] = body["entry"]
        msg.append("giriş: " + ("trend devam" if body["entry"] == "trend" else "kesişim"))
    if body.get("side") in ("both", "long", "short") and body["side"] != cfg["side"]:
        cfg["side"] = body["side"]
        msg.append(f"yön {body['side']}")
    sym = body.get("symbol")
    if isinstance(sym, str) and sym.endswith("/USDT") and sym != cfg["symbol"]:
        if st["pos"]:
            msg.append("coin değişmedi (açık pozisyon var)")
        else:
            cfg["symbol"], st["last_bar"], st["candles"], st["ind"], st["mark"], st["bt"] = sym, None, None, None, None, None
            msg.append(f"coin {sym}")
    try:
        eq = float(body.get("equity"))
        if eq >= 10 and eq != st["equity0"]:
            if st["trades"] or st["pos"]:
                msg.append("başlangıç bakiyesi değişmedi (işlem geçmişi var; sıfırla)")
            else:
                st["equity0"] = st["balance"] = st["day_start"] = eq
                msg.append(f"bakiye {eq:,.0f} $")
    except (TypeError, ValueError):
        pass
    if msg:
        _event(st, "Ayar: " + ", ".join(msg) + (" (açık pozisyona değil, sonraki işlemlere uygulanır)" if st["pos"] else ""))


def manual_close(st):
    if st["pos"] and st["mark"]:
        _close(st, st["mark"], int(datetime.now(timezone.utc).timestamp() * 1000), "Elle kapatıldı")


def summary(st):
    p, z = st["pos"], sizing(st["cfg"])
    pos = None
    if p:
        pnl, _ = close_pnl(p, st["mark"] or p["entry"])
        pos = {**p, "mark": st["mark"], "unreal": round(pnl, 2), "unreal_pct": round(pnl / p["bal_before"] * 100, 2)}
    tr = st["trades"]
    stats = {"n": len(tr)}
    if tr:
        pn = np.array([x["pnl_usd"] for x in tr])
        rr = np.array([x["r"] for x in tr if x["r"] is not None])
        stats.update(win_rate=round(float((pn > 0).mean()) * 100, 1), total=round(float(pn.sum()), 2),
                     avg=round(float(pn.mean()), 2), avg_r=round(float(rr.mean()), 3) if len(rr) else None,
                     liqs=sum(1 for x in tr if x["reason"] == "Likidasyon"), **significance(rr))
    today = datetime.now(timezone.utc).date().isoformat()
    return {k: st[k] for k in ("active", "started", "cfg", "equity0", "balance", "mark", "mark_t", "ind", "candles", "bt", "auto_last")} | {
        "pos": pos, "sizing": z, "stats": stats, "trades": tr[-100:][::-1], "events": st["events"][-25:][::-1],
        "today_pnl": round(st["balance"] - st["day_start"], 2) if st["day"] == today else 0.0,
        "halted": st["halted_day"] == today, "fee_pct": C.FUT_FEE_PCT, "slippage_pct": C.FUT_SLIPPAGE_PCT}


# ---------- Aynı kuralın geçmiş testi ----------

def backtest(src, cfg, days=30, symbols=None, progress=None):
    """Son 'days' gün. Sinyal kapanmış mumla; giriş sonraki mumun açılışında. Çıkış aynı zaman diliminin mum uçlarıyla
    (kötümser sıra). Bakiye bileşik büyür. symbols verilirse otomatik seçim taklit edilir: pozisyon yokken her kapanışta
    listede (hacim sırasıyla) sinyal veren ilk coin alınır; aynı anda tek pozisyon."""
    syms = symbols or [cfg["symbol"]]
    D, errors = {}, []
    for n, sym in enumerate(syms):
        try:
            df = src.history(sym, cfg["tf"], days).iloc[:-1].reset_index(drop=True)
            if len(df) >= 100:
                a = {k: df[k].to_numpy(float) for k in ("open", "high", "low", "close")}
                a["ts"] = df["ts"].to_numpy().astype(np.int64)
                a["e9"], a["e21"], a["e50"], a["r"] = indicators(df["close"])
                a["idx"] = {int(t): i for i, t in enumerate(a["ts"])}
                a["rng"] = (df["high"].rolling(200, min_periods=60).max() / df["low"].rolling(200, min_periods=60).min() - 1).to_numpy(float)
                D[sym] = a
        except Exception as e:
            errors.append(f"{sym}: {str(e)[:60]}")
        if progress:
            progress(n + 1, len(syms))
    if not D:
        raise ValueError("yeterli veri yok")
    order = [s for s in syms if s in D]
    timeline = sorted(set().union(*[set(a["ts"].tolist()) for a in D.values()]))
    entry_mode, tp_frac = cfg.get("entry", "cross"), sizing(cfg)["tp"]
    bal, eq0, pos, psym, trades, peak, mdd = 1000.0, 1000.0, None, None, [], 1000.0, 0.0
    day, day_start, halted, picks = None, bal, None, {}
    for t in timeline[1:]:
        d = datetime.fromtimestamp(t / 1000, timezone.utc).date()
        if d != day:
            day, day_start = d, bal
        if pos is None and halted != d and bal > 1:
            for sym in order:
                a = D[sym]
                i = a["idx"].get(t)
                if i is None or i < 1:
                    continue
                if len(order) > 1 and not (a["rng"][i - 1] >= tp_frac):
                    continue                                  # canlı taramadaki hareketsiz coin filtresiyle aynı
                s = signal_at(a["e9"], a["e21"], a["e50"], a["r"], a["close"], i - 1, cfg["side"], entry_mode)
                if s:
                    if bal - day_start <= -day_start * float(cfg["daily_loss_pct"]) / 100:
                        halted = d
                    else:
                        pos, psym = open_pos(bal, cfg, s, a["open"][i], t), sym
                        picks[sym] = picks.get(sym, 0) + 1
                    break
        if pos is not None:
            a = D[psym]
            i = a["idx"].get(t)
            if i is not None:
                hit = exit_check(pos, a["low"][i], a["high"][i])
                if hit:
                    tr = _trade(pos, hit[0], t, hit[1])
                    tr["symbol"] = psym
                    bal += tr["pnl_usd"]
                    trades.append(tr)
                    pos = None
                else:
                    update_be(pos, a["low"][i], a["high"][i])
        peak = max(peak, bal)
        mdd = max(mdd, 1 - bal / peak)
    if pos is not None:                                       # açık kalan pozisyon son fiyattan kapatılır
        a = D[psym]
        tr = _trade(pos, a["close"][-1], int(a["ts"][-1]), "Test sonu")
        tr["symbol"] = psym
        bal += tr["pnl_usd"]
        trades.append(tr)
    first = D[order[0]]
    c, o, ts = first["close"], first["open"], np.array(timeline)
    rr = np.array([t["r"] for t in trades if t["r"] is not None])
    pn = np.array([t["pnl_pct"] for t in trades])
    reasons = {}
    for t in trades:
        reasons[t["reason"]] = reasons.get(t["reason"], 0) + 1
    return {"generated": _now(), "cfg": dict(cfg), "days": days, "n": len(trades), "from": int(ts[0]), "to": int(ts[-1]),
            "total_pct": round((bal / eq0 - 1) * 100, 1), "max_dd": round(mdd * 100, 1),
            "win_rate": round(float((pn > 0).mean()) * 100, 1) if len(pn) else None,
            "avg_pct": round(float(pn.mean()), 3) if len(pn) else None, "avg_r": round(float(rr.mean()), 3) if len(rr) else None,
            "reasons": reasons, "per_day": round(len(trades) / days, 1),
            "buy_hold": round((c[-1] / o[0] - 1) * 100, 1) if len(order) == 1 else None,
            "auto": len(order) > 1, "n_symbols": len(order), "errors": errors[:10],
            "picks": dict(sorted(picks.items(), key=lambda x: -x[1])[:10]),
            "sizing": sizing(cfg), **significance(rr)}
