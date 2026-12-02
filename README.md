# Kripto Radar (Aşama 1 + 2: sinyal paneli ve backtest)

Binance spot USDT çiftlerini hacme göre tarar; 1s / 4s / günlük / haftalık / aylık
zaman dilimlerinde indikatör skoru, destek-direnç ve işlem planı (giriş, stop, 2 hedef,
kaldıraç ve pozisyon büyüklüğü önerisi) üretir. Emir AÇMAZ.

## Kurulum
    pip install -r requirements.txt
    python app.py --demo     # önce ağ gerektirmeyen sentetik veriyle dene
    python app.py            # gerçek Binance verisi
Sonra tarayıcıda http://127.0.0.1:8000 aç (demo için --port ile verdiğin port).

Binance'e erişim sorunu olursa (ülke/ağ engeli) VPN kullan ya da bana haber ver, veri adresini değiştirelim.

## Ayarlar
config.py: taranacak coin sayısı, zaman dilimi ağırlıkları, minimum skor, risk %, maksimum kaldıraç.

## Notlar
- Skorlar kapanmış mumlardan hesaplanır, oluşmakta olan mum dahil edilmez.
- Short sinyalleri vadeli işlem gerektirir; her spot coinin vadeli çifti olmayabilir.
- Yıllık dilim Binance'te yok; aylık mumlar uzun vadeli bağlamı verir.
- Sinyaller istatistiksel öneridir, kazanç garantisi vermez. Gerçek parayla kullanmadan önce
  backtest (Aşama 2) ve sanal işlem (Aşama 3) ile doğrulanmalıdır.

## Backtest
Panelde "Backtest" sekmesinden "Backtest'i çalıştır" düğmesine bas (Binance verisinde birkaç dakika sürer),
ya da terminalden: python backtest.py   (demo için: python backtest.py --demo)
Ayarlar (coin sayısı, gün, ücret, kayma) config.py içinde BT_ ile başlayan satırlardadır.
Sonuç backtest_results.json dosyasına kaydedilir.

## Deneyler (Backtest sekmesi)
"Deney ayarları" ile en az skor, stop mesafesi (ATR katı) ve en az ADX (yatay piyasa filtresi) değiştirilip
backtest tekrar çalıştırılabilir. İndirilen veri data_cache klasöründe 12 saat saklanır; tekrar denemeler hızlıdır.
Her deneme backtest_history.json'a kaydedilir ve panelde "Önceki denemeler" tablosunda karşılaştırılır.
Üst çubuktaki Hesap / Risk / Kaldıraç ayarları dolar gösterimini ve işlem planındaki teminat ile likidasyon hesabını belirler.

## Güvenilirlik testi (walk-forward)
Normal backtest iki nedenle iyimserdir: (1) bugün hacmi en yüksek coinleri geçmişe uygular (bugün popüler olanlar zaten
çok yükselmiş olanlardır), (2) ayarlar tüm geçmişe bakılarak seçilir. Backtest sekmesindeki "Güvenilirlik testini çalıştır"
(ya da `python robust.py`) bunları giderir:
- Aday havuzu: bugünün ilk 40 coini + geçmişte büyük olan coinler (config.py: WF_LEGACY). Her ay başında, o ana kadarki
  30 günlük hacme göre ilk N coin seçilir; yalnız onlarda işlem açılır.
- Walk-forward: ilk 365 gün yalnız ayar seçimi içindir. Sonra her 6 aylık pencerede, WF_GRID içindeki 48 ayardan
  yalnızca pencereden ÖNCE kapanmış işlemlere göre en iyisi seçilir ve pencerede denenir.
- Her sonuçta %95 bootstrap güven aralığı ve t-değeri gösterilir. Alt uç sıfırın üstünde değilse sonuç şansla açıklanabilir.
Tokenize hisseler (NVDAB, SOXLB, ...) ve sarmalanmış coinler config.py'deki EXCLUDE_BASES ile tarama ve testlerden çıkarılır.
İlk çalıştırma veri indirdiği için 25-30 dakika sürebilir; sonrakiler 12 saat boyunca önbellekten hızlıdır.
Binance'ten tamamen kalkmış coinlerin verisi alınamadığı için hayatta kalan yanlılığı tamamen sıfırlanamaz.

## BTC trend (ayrı sanal takip)
"BTC trend" sekmesi: BTC'nin son kapanmış günlük mumu EMA200'ün üstündeyse BTC tutulur, altındaysa nakitte kalınır.
Karar her gün 00:00 UTC'de bir kez verilir; ücret + kayma düşülür. Durum trend_state.json dosyasındadır;
"Sanal işlem" sekmesi (paper_state.json) ile hiçbir bağı yoktur. Gerçek emir verilmez.

## Scalp (ayrı sanal işlem)
"Scalp" sekmesi: tek coin, 1/3/5/15 dakikalık mumlar, aynı anda tek pozisyon. Mum kapanır kapanmaz EMA9/EMA21 kesişimi
(EMA50 trend ve RSI filtresiyle) aranır, giriş o anki fiyattan yapılır; çıkış hedef (kâr al), stop ya da likidasyondur.
Kaldıraç, teminat (% bakiye), risk (% bakiye / işlem), hedef (R katı) ve günlük kayıp sınırı ayarlanabilir.
Stop uzaklığı = risk / (teminat x kaldıraç). "Son 30 günü test et" aynı kuralı geçmiş veride dener.
Durum scalp_state.json'dadır; diğer sekmelere dokunmaz. Gerçek emir verilmez.
"Coini otomatik seç" açıkken pozisyon yokken her kapanışta hacme göre ilk 50 coin taranır; son kapanan mumda sinyal veren
coinlerden en yüksek hacimlisinde pozisyon açılır. Son 200 mumda hedef kadar hareket etmemiş coinler (stabil coinler vb.) atlanır.
Bu moddaki 30 günlük test hacme göre ilk 20 coinle yapılır.

## İndikatör kuralları + kaldıraç
Backtest sekmesinde "İndikatör + kaldıraç testini çalıştır" (ya da `python rules.py`). Donchian, EMA kesişimi, MACD,
RSI ve Supertrend kuralları BTC/ETH/SOL günlük mumlarında walk-forward ile test edilir; aynı kararlar 1x/3x/5x
kaldıraçla, vadeli ücret, funding ve likidasyon dahil karşılaştırılır. Ayarlar config.py'de RULE_ / FUT_ / FUNDING_ satırlarında.

## Momentum rotasyonu
Backtest sekmesinde "Momentum testini çalıştır" (ya da `python momentum.py`). Her pazartesi, o ayın hacme göre ilk 20
coini arasından son L günde en çok yükselen K coin eşit ağırlıkla bir hafta tutulur. Ayar (L, K, filtre) walk-forward ile
seçilir; sonuç hesabın %'si olarak, aynı coinleri eşit ağırlıkla tutmak, BTC al-tut ve BTC trend (EMA200) ile karşılaştırılır.
Ayarlar config.py'de MOM_ ile başlayan satırlardadır. Güvenilirlik testinin indirdiği veriyi kullanır.

Stop türü: "Yakın destek/direnç" stopu en yakın seviyenin ötesine koyar (ATR çarpanı neredeyse etkisiz kalır); "Sabit ATR" stopu tam olarak çarpan x ATR uzaklığa koyar.
