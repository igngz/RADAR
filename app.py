"""Kripto Radar — tarama + sinyal + backtest + web paneli (emir açmaz, sadece öneri üretir).

Çalıştır:   python app.py            (Binance verisi)
            python app.py --demo     (ağ gerektirmeyen sentetik veri)
"""
import argparse
import json
import threading
from urllib.parse import parse_qs, urlparse
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import backtest
import config as C
import paper
import momentum
import robust
import rules
import scalp
import trend_paper
from signals import analyze_symbol

STATE = {"results": [], "status": {"scanning": False, "progress": 0, "total": 0, "last_scan": None, "error": None, "source": "", "demo": False, "errors": []}}
LOCK = threading.Lock()
SCAN_LOCK = threading.Lock()
BT_LOCK = threading.Lock()
BT = {"running": False, "kind": None, "progress": 0, "total": 0, "error": None}
BT_FILE = Path(__file__).parent / "backtest_results.json"
ROBUST_FILE = Path(__file__).parent / "robust_results.json"
MOM_FILE = Path(__file__).parent / "momentum_results.json"
RULES_FILE = Path(__file__).parent / "rules_results.json"
HIST_FILE = Path(__file__).parent / "backtest_history.json"
PAPER_FILE = Path(__file__).parent / "paper_state.json"
PAPER = paper.load(PAPER_FILE)
STATIC = Path(__file__).parent / "static"
TREND_FILE = Path(__file__).parent / "trend_state.json"      # BTC trend takibi: ayrı dosya, paper_state.json'a dokunmaz
TREND = trend_paper.load(TREND_FILE)
TREND_LOCK = threading.Lock()
TREND_STATUS = {"error": None}
SCALP_FILE = Path(__file__).parent / "scalp_state.json"      # scalp sekmesi: ayrı dosya, diğer sekmelere dokunmaz
SCALP = scalp.load(SCALP_FILE)
SCALP_LOCK = threading.Lock()
SCALP_STATUS = {"error": None, "bt_running": False, "bt_error": None, "bt_progress": ""}
SCALP_SYMS = {"list": [], "t": 0}                            # scalp coin listesi: hacme göre ilk 50, taramadan bağımsız


def run_scan(source):
    if not SCAN_LOCK.acquire(blocking=False):
        return
    try:
        with LOCK:
            STATE["status"].update(scanning=True, progress=0, error=None, errors=[])
        items = source.symbols(C.TOP_N)
        with LOCK:
            STATE["status"]["total"] = len(items)
        results, errors = [], []
        for i, info in enumerate(items):
            try:
                dfs, live = {}, None
                for tf in C.TIMEFRAMES:
                    df = source.ohlcv(info["symbol"], tf)
                    if tf == "1h":
                        live = {"ts": int(df["ts"].iloc[-1]), "open": float(df["open"].iloc[-1])}   # oluşmakta olan 1s mum (giriş fiyatı için)
                    dfs[tf] = df.iloc[:-1].reset_index(drop=True)   # oluşmakta olan son mumu at
                r = analyze_symbol(info, dfs, C.PAPER_PARAMS)
                if r:
                    results.append(r)
                with LOCK:
                    paper.tick_symbol(PAPER, info, dfs, live)
            except Exception as e:  # tek coin hata verirse taramayı durdurma
                errors.append(f"{info['symbol']}: {e}")
            with LOCK:
                STATE["status"]["progress"] = i + 1
        results.sort(key=lambda r: -abs(r["score"]))
        with LOCK:
            paper.manage_missing(PAPER, source, {i["symbol"] for i in items})
            paper.save(PAPER_FILE, PAPER)
            STATE["results"] = results
            STATE["status"].update(last_scan=datetime.now(timezone.utc).isoformat(), errors=errors[:10])
    except Exception as e:
        with LOCK:
            STATE["status"]["error"] = str(e)
    finally:
        with LOCK:
            STATE["status"]["scanning"] = False
        SCAN_LOCK.release()


CHART = {"src": None}
CHART_LOCK = threading.Lock()


def chart_data(source, symbol, tf):
    """Açık bir sanal pozisyonun grafiği için mumlar: girişten biraz öncesinden şimdiye."""
    with LOCK:
        pos = next((p for p in PAPER["open"] if p["symbol"] == symbol), None)
    if pos is None or tf not in ("1h", "4h"):
        return None
    with CHART_LOCK:
        if CHART["src"] is None:
            CHART["src"] = source.__class__()      # tarama kaynağından ayrı bağlantı
        df = CHART["src"].ohlcv(symbol, tf)
    step = 3600000 * (4 if tf == "4h" else 1)
    n = int(min(400, max(70, (time.time() * 1000 - pos["entry_ts"]) // step + 40)))
    df = df.tail(n)
    rows = [[int(r.ts), float(r.open), float(r.high), float(r.low), float(r.close)] for r in df.itertuples()]
    return {"symbol": symbol, "tf": tf, "candles": rows}


def price_loop(source):
    """Açık sanal pozisyonların son fiyatını tam taramayı beklemeden birkaç saniyede bir günceller."""
    while True:
        time.sleep(C.PRICE_REFRESH_SEC)
        try:
            with LOCK:
                syms = [p["symbol"] for p in PAPER["open"]]
            if not syms:
                continue
            px = source.prices(syms)
            with LOCK:
                for p in PAPER["open"]:
                    if p["symbol"] in px:
                        p["mark"] = px[p["symbol"]]
        except Exception:
            pass                                  # geçici ağ hatası: bir sonraki turda yeniden dener


def clean_params(p):
    def num(k, lo, hi, d):
        try:
            return min(hi, max(lo, float(p.get(k, d))))
        except (TypeError, ValueError):
            return d
    yes = lambda k, d: 1 if p.get(k, d) in (1, True, "1", "true") else 0
    return {"min_score": num("min_score", 0, 100, C.MIN_SCORE), "stop_atr": num("stop_atr", 0.5, 6, C.STOP_ATR),
            "min_adx": num("min_adx", 0, 60, C.MIN_ADX), "stop_snap": yes("stop_snap", C.STOP_SNAP),
            "n_symbols": int(num("n_symbols", 3, 60, C.BT_SYMBOLS)), "new_only": yes("new_only", 0),
            "days": int(num("days", 90, 1825, C.BT_DAYS)), "max_hold_h": int(num("max_hold_h", 24, 720, C.BT_MAX_HOLD_H)),
            "cost_mult": num("cost_mult", 0.5, 5, 1.0)}


def run_backtest(source, params=None):
    if not BT_LOCK.acquire(blocking=False):
        return
    try:
        with LOCK:
            BT.update(running=True, kind="basic", progress=0, total=(params or {}).get("n_symbols", C.BT_SYMBOLS), error=None)

        def cb(i, n):
            with LOCK:
                BT.update(progress=i, total=n)

        res = backtest.run(source.__class__(), (params or {}).get("n_symbols", C.BT_SYMBOLS), (params or {}).get("days", C.BT_DAYS), cb, params)   # tarama kaynağından ayrı bir bağlantı
        res["source"], res["demo"] = source.name, source.demo
        BT_FILE.write_text(json.dumps(res), encoding="utf-8")
        keep = lambda m: {k: m.get(k) for k in ("n", "win_rate", "expectancy", "total_r", "profit_factor", "max_dd")}
        hist = json.loads(HIST_FILE.read_text(encoding="utf-8")) if HIST_FILE.exists() else []
        hist.append({"t": res["generated"], "params": res["params"], "demo": source.demo,
                     "all": keep(res["overall"]), "first": keep(res["first"]), "last": keep(res["last"])})
        HIST_FILE.write_text(json.dumps(hist[-30:]), encoding="utf-8")
    except Exception as e:
        with LOCK:
            BT["error"] = str(e)
    finally:
        with LOCK:
            BT["running"] = False
        BT_LOCK.release()


def run_robust(source, params):
    if not BT_LOCK.acquire(blocking=False):
        return
    try:
        with LOCK:
            BT.update(running=True, kind="robust", progress=0, total=0, error=None)

        def cb(i, n):
            with LOCK:
                BT.update(progress=i, total=n)

        p = {k: params[k] for k in ("min_score", "stop_atr", "min_adx", "stop_snap", "n_symbols", "days", "max_hold_h", "cost_mult")}
        res = robust.run(source.__class__(), p, cb)
        res["source"], res["demo"] = source.name, source.demo
        ROBUST_FILE.write_text(json.dumps(res), encoding="utf-8")
    except Exception as e:
        with LOCK:
            BT["error"] = str(e)
    finally:
        with LOCK:
            BT["running"] = False
        BT_LOCK.release()


def run_momentum(source, params):
    if not BT_LOCK.acquire(blocking=False):
        return
    try:
        with LOCK:
            BT.update(running=True, kind="momentum", progress=0, total=0, error=None)

        def cb(i, n):
            with LOCK:
                BT.update(progress=i, total=n)

        res = momentum.run(source.__class__(), {"days": params["days"], "cost_mult": params["cost_mult"]}, cb)
        res["source"], res["demo"] = source.name, source.demo
        MOM_FILE.write_text(json.dumps(res), encoding="utf-8")
    except Exception as e:
        with LOCK:
            BT["error"] = str(e)
    finally:
        with LOCK:
            BT["running"] = False
        BT_LOCK.release()


def run_rules(source, params):
    if not BT_LOCK.acquire(blocking=False):
        return
    try:
        with LOCK:
            BT.update(running=True, kind="rules", progress=0, total=0, error=None)

        def cb(i, n):
            with LOCK:
                BT.update(progress=i, total=n)

        res = rules.run(source.__class__(), {"days": params["days"]}, cb)
        res["source"], res["demo"] = source.name, source.demo
        RULES_FILE.write_text(json.dumps(res), encoding="utf-8")
    except Exception as e:
        with LOCK:
            BT["error"] = str(e)
    finally:
        with LOCK:
            BT["running"] = False
        BT_LOCK.release()


def scalp_loop(source):
    """Scalp: 5 saniyede bir seçili coinin kısa vadeli mumlarını çeker; pozisyonu yönetir, kapanışta sinyal arar."""
    src = None
    while True:
        try:
            src = src or source.__class__()
            if time.time() - SCALP_SYMS["t"] > 600:
                SCALP_SYMS["t"] = time.time()
                try:
                    SCALP_SYMS["list"] = [x["symbol"] for x in src.symbols(50)]
                except Exception:
                    SCALP_SYMS["t"] = time.time() - 540     # bir dakika sonra yeniden dene
            with SCALP_LOCK:
                due, cfg = scalp.auto_due(SCALP), dict(SCALP["cfg"])
            if due:                                           # otomatik seçim: ağ taraması kilit dışında
                res = scalp.auto_scan(src, cfg, SCALP_SYMS["list"] or [cfg["symbol"]])
                with SCALP_LOCK:
                    scalp.auto_apply(SCALP, res)
                    scalp.save(SCALP_FILE, SCALP)
            with SCALP_LOCK:
                if SCALP["active"] or SCALP["pos"] or SCALP["mark"] is None or time.time() % 30 < 5:
                    scalp.tick(SCALP, src)
                    scalp.save(SCALP_FILE, SCALP)
                SCALP_STATUS["error"] = None
        except Exception as e:
            with SCALP_LOCK:
                SCALP_STATUS["error"] = str(e)[:200]
        time.sleep(5)


def run_scalp_bt(source):
    try:
        with SCALP_LOCK:
            cfg = dict(SCALP["cfg"])
        syms = (SCALP_SYMS["list"][:20] or None) if cfg.get("auto") else None   # otomatik mod: hacme göre ilk 20 coin

        def cb(i, n):
            with SCALP_LOCK:
                SCALP_STATUS["bt_progress"] = f"{i}/{n}"
        res = scalp.backtest(source.__class__(), cfg, 30, syms, cb)
        with SCALP_LOCK:
            SCALP["bt"] = res
            scalp.save(SCALP_FILE, SCALP)
            SCALP_STATUS["bt_error"] = None
    except Exception as e:
        with SCALP_LOCK:
            SCALP_STATUS["bt_error"] = str(e)[:200]
    finally:
        with SCALP_LOCK:
            SCALP_STATUS["bt_running"] = False


def trend_once(src):
    df = src.ohlcv(trend_paper.SYMBOL, "1d")
    with TREND_LOCK:
        trend_paper.tick(TREND, df)
        trend_paper.save(TREND_FILE, TREND)
        TREND_STATUS["error"] = None


def trend_loop(source):
    """BTC trend takibi: dakikada bir BTC günlük mumlarını çeker; yeni günlük kapanışta kuralı uygular."""
    src = None
    while True:
        try:
            src = src or source.__class__()                   # tarama ve fiyat döngüsünden ayrı bağlantı
            trend_once(src)
        except Exception as e:
            with TREND_LOCK:
                TREND_STATUS["error"] = str(e)[:200]
        time.sleep(60)


def scan_loop(source):
    while True:
        run_scan(source)
        time.sleep(C.SCAN_INTERVAL_SEC)


class Handler(BaseHTTPRequestHandler):
    source = None

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", f"{ctype}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, (STATIC / "index.html").read_bytes(), "text/html")
        elif self.path == "/api/signals":
            with LOCK:
                self._send(200, json.dumps({"status": STATE["status"], "results": STATE["results"], "min_score": C.PAPER_PARAMS["min_score"], "risk_pct": C.RISK_PER_TRADE_PCT, "params": C.PAPER_PARAMS}))
        elif self.path == "/api/paper":
            with LOCK:
                self._send(200, json.dumps(paper.summary(PAPER)))
        elif self.path == "/api/scalp":
            with SCALP_LOCK:
                syms = SCALP_SYMS["list"] + [r["symbol"] for r in STATE["results"] if r["symbol"] not in SCALP_SYMS["list"]]
                self._send(200, json.dumps({**scalp.summary(SCALP), **SCALP_STATUS, "symbols": syms}))
        elif self.path == "/api/trend":
            with TREND_LOCK:
                self._send(200, json.dumps({**trend_paper.summary(TREND), "error": TREND_STATUS["error"]}))
        elif self.path.startswith("/api/paper/chart"):
            q = parse_qs(urlparse(self.path).query)
            try:
                res = chart_data(self.source, (q.get("symbol") or [""])[0], (q.get("tf") or ["1h"])[0])
                self._send(200 if res else 404, json.dumps(res or {"error": "Bu coinde açık pozisyon yok"}))
            except Exception as e:
                self._send(502, json.dumps({"error": str(e)}))
        elif self.path == "/api/backtest":
            result = json.loads(BT_FILE.read_text(encoding="utf-8")) if BT_FILE.exists() else None
            hist = json.loads(HIST_FILE.read_text(encoding="utf-8")) if HIST_FILE.exists() else []
            rob = json.loads(ROBUST_FILE.read_text(encoding="utf-8")) if ROBUST_FILE.exists() else None
            mom = json.loads(MOM_FILE.read_text(encoding="utf-8")) if MOM_FILE.exists() else None
            rls = json.loads(RULES_FILE.read_text(encoding="utf-8")) if RULES_FILE.exists() else None
            with LOCK:
                self._send(200, json.dumps({"status": BT, "result": result, "history": hist, "robust": rob, "momentum": mom, "rules": rls}))
        else:
            self._send(404, '{"error":"bulunamadı"}')

    def do_POST(self):
        if self.path == "/api/scan":
            threading.Thread(target=run_scan, args=(self.source,), daemon=True).start()
            self._send(202, '{"ok":true}')
        elif self.path == "/api/paper":
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            except ValueError:
                body = {}
            global PAPER
            with LOCK:
                act = body.get("action")
                if act == "start":
                    paper.set_active(PAPER, True)
                elif act == "stop":
                    paper.set_active(PAPER, False)
                elif act == "config":
                    def num(k):
                        try:
                            return float(body.get(k))
                        except (TypeError, ValueError):
                            return None
                    paper.set_config(PAPER, num("equity"), num("risk_pct"), body.get("size_mode"), num("lev"), num("margin_pct"))
                elif act == "reset":
                    keep = (PAPER["equity0"], PAPER["risk_pct"])
                    PAPER = paper.new_state()
                    PAPER["equity0"], PAPER["risk_pct"] = keep
                paper.save(PAPER_FILE, PAPER)
            self._send(200, '{"ok":true}')
        elif self.path == "/api/scalp":
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            except ValueError:
                body = {}
            global SCALP
            act, start_bt = body.get("action"), False
            with SCALP_LOCK:
                if act == "start":
                    scalp.set_active(SCALP, True)
                elif act == "stop":
                    scalp.set_active(SCALP, False)
                elif act == "close":
                    scalp.manual_close(SCALP)
                elif act == "config":
                    scalp.set_config(SCALP, body)
                elif act == "reset":
                    SCALP = scalp.new_state(SCALP["equity0"], SCALP["cfg"])
                    scalp._event(SCALP, "Sıfırlandı")
                elif act == "backtest" and not SCALP_STATUS["bt_running"]:
                    SCALP_STATUS["bt_running"], start_bt = True, True
                scalp.save(SCALP_FILE, SCALP)
            if start_bt:
                threading.Thread(target=run_scalp_bt, args=(self.source,), daemon=True).start()
            self._send(200, '{"ok":true}')
        elif self.path == "/api/trend":
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            except ValueError:
                body = {}
            global TREND
            act = body.get("action")
            with TREND_LOCK:
                if act == "start":
                    trend_paper.set_active(TREND, True)
                elif act == "stop":
                    trend_paper.set_active(TREND, False)
                elif act == "equity":
                    try:
                        trend_paper.set_equity(TREND, float(body.get("equity")))
                    except (TypeError, ValueError):
                        pass
                elif act == "reset":
                    TREND = trend_paper.new_state(TREND["equity0"])
                    trend_paper._event(TREND, "Sıfırlandı")
                trend_paper.save(TREND_FILE, TREND)
            if act == "start":                                  # kuralı hemen bir kez uygula
                threading.Thread(target=lambda: self._trend_now(), daemon=True).start()
            self._send(200, '{"ok":true}')
        elif self.path in ("/api/backtest", "/api/robust", "/api/momentum", "/api/rules"):
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            except ValueError:
                body = {}
            fn = {"/api/backtest": run_backtest, "/api/robust": run_robust, "/api/momentum": run_momentum, "/api/rules": run_rules}[self.path]
            threading.Thread(target=fn, args=(self.source, clean_params(body)), daemon=True).start()
            self._send(202, '{"ok":true}')
        else:
            self._send(404, '{"error":"bulunamadı"}')

    def _trend_now(self):
        try:
            trend_once(self.source.__class__())
        except Exception as e:
            with TREND_LOCK:
                TREND_STATUS["error"] = str(e)[:200]

    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="Sentetik veriyle çalış (ağ gerekmez)")
    ap.add_argument("--port", type=int, default=C.PORT)
    args = ap.parse_args()
    from datasource import BinanceSource, DemoSource
    source = DemoSource() if args.demo else BinanceSource()
    STATE["status"].update(source=source.name, demo=source.demo)
    Handler.source = source
    threading.Thread(target=scan_loop, args=(source,), daemon=True).start()
    threading.Thread(target=price_loop, args=(source,), daemon=True).start()
    threading.Thread(target=trend_loop, args=(source,), daemon=True).start()
    threading.Thread(target=scalp_loop, args=(source,), daemon=True).start()
    print(f"Panel: http://{C.HOST}:{args.port}   (kaynak: {source.name})")
    ThreadingHTTPServer((C.HOST, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
