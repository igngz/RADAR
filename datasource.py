"""Veri kaynakları: Binance (ccxt) ve çevrimdışı deneme için sentetik DEMO verisi."""
import zlib

import numpy as np
import pandas as pd

import config as C

COLS = ["ts", "open", "high", "low", "close", "volume"]


def excluded(symbol):
    """Kripto olmayan (tokenize hisse), sarmalanmış ya da stabil coinler."""
    base = symbol.split("/")[0]
    return base in C.EXCLUDE_BASES or base in C.STABLES or not base.isascii()


def _ms(index):
    return ((index - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1ms")).astype("int64")


class BinanceSource:
    name = "Binance"
    demo = False

    def __init__(self):
        import ccxt
        self.ex = ccxt.binance({"enableRateLimit": True, "options": {"defaultType": "spot"}})
        self.ex.load_markets()

    def symbols(self, top_n):
        out = []
        for sym, t in self.ex.fetch_tickers().items():
            m = self.ex.markets.get(sym)
            if not m or not m.get("spot") or not m.get("active") or m["quote"] != "USDT":
                continue
            base = m["base"]
            if excluded(sym) or base.endswith(("UP", "DOWN", "BULL", "BEAR", "USD")):
                continue
            out.append({"symbol": sym, "price": t["last"], "change24h": t.get("percentage"), "volume": t.get("quoteVolume") or 0})
        return sorted(out, key=lambda x: -x["volume"])[:top_n]

    def prices(self, symbols):
        """Yalnızca verilen coinlerin anlık fiyatı (hafif çağrı)."""
        return {s: float(t["last"]) for s, t in self.ex.fetch_tickers(list(symbols)).items() if t.get("last")}

    def ohlcv(self, symbol, tf, limit=None):
        rows = self.ex.fetch_ohlcv(symbol, tf, limit=limit or C.CANDLES)
        return pd.DataFrame(rows, columns=COLS)

    def history(self, symbol, tf, days):
        """Sayfalayarak uzun geçmiş çeker."""
        since = self.ex.milliseconds() - days * 86400000
        rows = []
        while True:
            batch = self.ex.fetch_ohlcv(symbol, tf, since=since, limit=1000)
            if not batch:
                break
            rows += batch
            since = batch[-1][0] + 1
            if len(batch) < 1000:
                break
        return pd.DataFrame(rows, columns=COLS).drop_duplicates("ts").reset_index(drop=True)


class DemoSource:
    """Gerçek veri değildir. Arayüzü ve mantığı ağ olmadan denemek içindir."""
    name = "DEMO (sentetik veri)"
    demo = True
    NAMES = ["BTC", "ETH", "BNB", "SOL", "XRP", "DOGE", "ADA", "AVAX", "LINK", "DOT", "TRX", "MATIC", "LTC", "ATOM", "NEAR",
             "UNI", "APT", "ARB", "OP", "INJ", "SUI", "FIL", "AAVE", "ETC", "XLM", "HBAR", "TIA", "SEI", "RUNE", "ALGO"]
    _cache = {}

    def _hourly(self, base):
        if base not in self._cache:
            rng = np.random.default_rng(zlib.crc32(base.encode()))
            n = 24 * 365 * 6
            drift = np.repeat(rng.normal(0, 0.0003, n // 700 + 1), 700)[:n]
            ret = drift + rng.normal(0, 0.006, n)
            close = rng.uniform(0.2, 3000) * np.exp(np.cumsum(ret))
            open_ = np.concatenate([[close[0]], close[:-1]])
            hi = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.002, n)))
            lo = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.002, n)))
            vol = rng.lognormal(10, 0.5, n) * (1 + 3 * np.abs(ret) / 0.006)
            idx = pd.date_range(end=pd.Timestamp.now("UTC").floor("h"), periods=n, freq="h")
            self._cache[base] = pd.DataFrame({"open": open_, "high": hi, "low": lo, "close": close, "volume": vol}, index=idx)
        return self._cache[base]

    def symbols(self, top_n):
        out = []
        for i, b in enumerate(self.NAMES[:top_n]):
            d = self._hourly(b)
            out.append({"symbol": f"{b}/USDT", "price": float(d["close"].iloc[-1]),
                        "change24h": float((d["close"].iloc[-1] / d["close"].iloc[-25] - 1) * 100),
                        "volume": float(1e9 / (i + 1))})
        return out

    _mcache = {}

    def _minute(self, base):
        """Son 45 günün sentetik 1 dakikalık verisi (scalp sekmesini ağsız denemek için)."""
        if base not in self._mcache:
            rng = np.random.default_rng(zlib.crc32((base + "m").encode()))
            n = 60 * 24 * 45
            ret = np.repeat(rng.normal(0, 0.00012, n // 240 + 1), 240)[:n] + rng.normal(0, 0.0012, n)
            close = float(self._hourly(base)["close"].iloc[-1]) * np.exp(np.cumsum(ret) - np.sum(ret))
            open_ = np.concatenate([[close[0]], close[:-1]])
            hi = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.0004, n)))
            lo = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.0004, n)))
            idx = pd.date_range(end=pd.Timestamp.now("UTC").floor("min"), periods=n, freq="min")
            self._mcache[base] = pd.DataFrame({"open": open_, "high": hi, "low": lo, "close": close,
                                               "volume": rng.lognormal(5, 0.5, n)}, index=idx)
        return self._mcache[base]

    def _src(self, symbol, tf):
        base = symbol.split("/")[0]
        if tf.endswith("m") and not tf.endswith("M") and tf != "1M":
            d = self._minute(base)
            return d if tf == "1m" else d.resample(tf.replace("m", "min")).agg(
                {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
        return self._rs(self._hourly(base), tf)

    @staticmethod
    def _rs(d, tf):
        if tf == "1h":
            return d
        kw = {"4h": ("4h", {}), "1d": ("1D", {}), "1w": ("W-MON", {"closed": "left", "label": "left"}), "1M": ("MS", {})}[tf]
        return d.resample(kw[0], **kw[1]).agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()

    def prices(self, symbols):
        return {s: float(self._hourly(s.split("/")[0])["close"].iloc[-1]) for s in symbols}

    def ohlcv(self, symbol, tf, limit=None):
        d = self._src(symbol, tf).tail(limit or C.CANDLES).copy()
        d.insert(0, "ts", _ms(d.index))
        return d.reset_index(drop=True)

    def history(self, symbol, tf, days):
        d = self._src(symbol, tf).copy()
        d = d[d.index >= pd.Timestamp.now("UTC") - pd.Timedelta(days=days)]
        d.insert(0, "ts", _ms(d.index))
        return d.reset_index(drop=True)
