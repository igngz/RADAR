"""Kripto Radar ayarları. Değerleri burada değiştirebilirsin."""

TOP_N = 30                    # Hacme göre taranacak coin sayısı (USDT çiftleri)
TIMEFRAMES = ["1h", "4h", "1d", "1w", "1M"]   # Binance en uzun 1M (aylık) verir
CANDLES = 600                 # Her zaman diliminde çekilecek mum sayısı
MIN_CANDLES = 30              # Bir zaman diliminin analize girmesi için gereken kapanmış mum

# Zaman dilimi ağırlıkları: uzun vadeli trend daha çok söz sahibi
TF_WEIGHTS = {"1h": 1.0, "4h": 2.0, "1d": 3.0, "1w": 1.5, "1M": 0.5}

MIN_SCORE = 40                # Sinyal için gereken minimum |skor| (0-100)
SCAN_INTERVAL_SEC = 300       # Otomatik tarama aralığı
PRICE_REFRESH_SEC = 10        # Açık sanal pozisyonların anlık fiyat yenileme aralığı

# Risk yönetimi (öneri hesapları için)
RISK_PER_TRADE_PCT = 1.0      # Bir işlemde hesabın en fazla %kaçı riske edilsin
MAX_LEVERAGE = 3              # Önerilecek en yüksek kaldıraç

STABLES = {"USDC", "FDUSD", "TUSD", "USDP", "DAI", "BUSD", "USDE", "EUR", "TRY", "AEUR", "PAXG", "XUSD", "USD1", "RLUSD", "USDS", "USDD", "USDG", "PYUSD", "BFUSD", "U"}
# Kripto olmayan ya da başka bir varlığı birebir izleyen coinler: taramadan ve backtestten çıkarılır.
# Binance'in tokenize hisseleri (NVDAB, SOXLB, ...) adın sonuna "B" eklenmiş hisse kodlarıdır.
EXCLUDE_BASES = {"NVDAB", "SOXLB", "SOXSB", "SKHYB", "SNDKB", "NBISB", "ANTB", "SPCXB", "GOOGLB", "MSTRB", "CRCLB",
                 "KORUB", "MUB", "INTCB", "SNXXB", "QQQB", "TQQQB", "AAPLB", "TSLAB", "AMZNB", "METAB", "MSFTB", "COINB",
                 "SPYB", "AMDB", "PLTRB", "HOODB", "CBRSB",
                 "WBTC", "WBETH", "BETH", "XAUT", "PAXG"}   # sarmalanmış coinler ve altın
HOST, PORT = "127.0.0.1", 8000

# Backtest
BT_SYMBOLS = 10               # Hacme göre ilk kaç coin test edilsin
BT_DAYS = 1460                 # Kaç günlük geçmiş test edilsin
BT_FEE_PCT = 0.10             # İşlem ücreti (her yön için, %) — Binance spot standardı
BT_SLIPPAGE_PCT = 0.05        # Tahmini kayma (her yön için, %)
BT_MAX_HOLD_H = 240           # Pozisyon en fazla kaç saat tutulsun (zaman aşımı)

MIN_STOP_PCT = 0.6            # Stop mesafesi bundan darsa sinyal atlanır (ücretler kârı yer)

# Deney parametreleri (panelden Backtest sekmesinde de değiştirilebilir)
STOP_ATR = 1.5                # Stop mesafesi: 4 saatlik ATR'nin kaç katı
MIN_ADX = 0                   # 4 saatlik ADX bu değerin altındaysa sinyal verme (0 = kapalı)
CACHE_DIR = "data_cache"      # İndirilen geçmiş veri burada saklanır, deneyler saniyeler sürer
CACHE_HOURS = 12              # Önbellek bu kadar saat geçerli
STOP_SNAP = 1                # 1: stop en yakın destek/direncin ötesine konur (eski), 0: stop tam olarak STOP_ATR x ATR

# Backtest'te kullanılan ilk 10 coin ("yeni coinler" testinde hariç tutulur)
BT_BASE_UNIVERSE = ["BNB/USDT", "BTC/USDT", "ETH/USDT", "HYPE/USDT", "NEAR/USDT", "SOL/USDT", "SOXLB/USDT", "WLFI/USDT", "XRP/USDT", "ZEC/USDT"]

# Güvenilirlik testi (walk-forward, zaman noktası bazlı coin evreni)
WF_POOL_TOP = 40              # Aday havuzu: bugün hacme göre ilk bu kadar coin ...
WF_LEGACY = ["BTC", "ETH", "BNB", "XRP", "ADA", "SOL", "DOGE", "DOT", "AVAX", "SHIB", "TRX", "LTC", "LINK", "ATOM",
             "ETC", "BCH", "NEAR", "UNI", "FIL", "XLM", "ALGO", "APE", "SAND", "MANA", "AXS", "GALA", "AAVE", "VET",
             "ICP", "CHZ", "EGLD", "THETA", "LUNC", "OP", "APT", "ARB", "EOS", "NEO", "ZIL", "ENJ", "CRV", "1INCH",
             "GMT", "FTT", "WAVES", "KAVA", "ROSE", "DYDX", "IMX", "LDO"]   # ... + geçmişte büyük olan coinler (bugün düşmüş olsalar da)
WF_TRAIN_DAYS = 365           # İlk parametre seçimi için en az bu kadar geçmiş
WF_TEST_DAYS = 182            # Her test penceresinin uzunluğu (parametre her pencerede yeniden seçilir)
WF_MIN_TRAIN_TRADES = 30      # Bir ayarın seçilebilmesi için eğitim döneminde gereken en az işlem
# Güvenilirlik testinde karşılaştırılan strateji varyantları (her biri aynı walk-forward sürecinden geçer).
# long_only: short yok · regime: BTC günlük kapanışı EMA200'ün üstündeyse yalnız long, altındaysa yalnız short
# exit "trail": TP yok, stop en uç fiyatı (stop mesafesi kadar geriden) takip eder
WF_VARIANTS = [
    {"name": "Mevcut kurallar", "set": {}},
    {"name": "Yalnız long", "set": {"long_only": 1}},
    {"name": "BTC rejim filtresi", "set": {"regime": 1}},
    {"name": "İz süren stop", "set": {"exit": "trail", "max_hold_h": 720}},
    {"name": "Rejim + iz süren stop", "set": {"regime": 1, "exit": "trail", "max_hold_h": 720}},
    {"name": "Yalnız long + rejim + iz süren stop", "set": {"long_only": 1, "regime": 1, "exit": "trail", "max_hold_h": 720}},
]
# Momentum rotasyonu: her pazartesi 00:00 UTC'de evrendeki coinler son L günün getirisine göre sıralanır,
# en güçlü K tanesi eşit ağırlıkla bir hafta tutulur. Filtre: none (hep yatırımda), abs (yalnız getirisi pozitif
# olanlar, gerisi nakit), btc (BTC günlük kapanışı EMA200'ün altındaysa tamamen nakit).
MOM_UNIVERSE = 20             # Her ay hacme göre ilk kaç coin arasından seçilsin
MOM_GRID = {"lookback": [7, 14, 28, 56], "top_k": [1, 3, 5], "filter": ["none", "abs", "btc"]}
MOM_DEFAULT = {"lookback": 28, "top_k": 3, "filter": "abs"}   # karşılaştırma için sabit bir ayar
MOM_MIN_TRAIN_WEEKS = 26
# İndikatör kuralları testi (rules.py): günlük mumlar, vadeli işlem varsayımı, 1x ve kaldıraçlı
RULE_ASSETS = ["BTC/USDT", "ETH/USDT", "SOL/USDT"]   # hesap bunlara eşit bölünür
RULE_LEVERAGES = [1, 3, 5]
FUT_FEE_PCT = 0.05            # vadeli taker ücreti (yön başına, %)
FUT_SLIPPAGE_PCT = 0.03       # tahmini kayma (yön başına, %)
FUNDING_PCT_DAY = 0.03        # günlük funding varsayımı (%0,01 / 8 saat); long öder, short alır
WF_GRID = {"min_score": [40, 50, 60, 70], "stop_atr": [1.5, 2.5, 3.5, 5.0], "min_adx": [0, 20, 25]}

# Sanal işlem (paper trading) ve Sinyaller sekmesinin kullandığı kural seti.
# Backtest'te en iyi çıkan ayar; HENÜZ canlıda doğrulanmadı.
PAPER_PARAMS = {"min_score": 60, "stop_atr": 3.5, "stop_snap": 0, "min_adx": 25, "max_hold_h": 240, "cost_mult": 1.0}
