# AgroTrack Apple

Starking elmasının normal soğuk hava deposunda hasattan depolamaya, nakliyeye ve teslimata kadar izlenmesi için Python/Streamlit prototipi.

## Özellikler
- SQLite ile parti, çevresel ölçüm ve kalite değerlendirmesi kaydı
- Sıcaklık, bağıl nem ve zaman geçmişi
- Hasat sonrası geçen süre ve veri bütünlüğü kontrolleri
- Deneysel raf ömrü modeli: ürün/parti ölçümleri ile kalite sınırına ulaşma zamanını ilişkilendirir
- Kalibrasyon verisi yoksa tahmini kalan raf ömrü üretmez; bunun yerine veri eksikliğini bildirir
- CSV dışa aktarma

## Kurulum
Python 3.10+ önerilir.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Tarayıcıda Streamlit adresi açılır.

## İlk kullanım
1. **Parti oluştur** bölümünde Starking elma partisi ve hasat bilgilerini kaydedin.
2. **Ölçüm ekle** bölümünde sensörden veya manuel olarak sıcaklık/nem/zaman kaydı girin.
3. **Kalite değerlendirmesi** bölümünde aynı partiye ait ağırlık, sertlik, renk ve çürüme gözlemlerini düzenli aralıklarla girin.
4. **Raf ömrü analizi** bölümünde kalite sınırına ulaşma kriterini tanımlayın ve yeterli deney verisi oluştuğunda kalibrasyon yapın.

## Bilimsel kullanım ve sınırlar
Bu uygulama bir araştırma prototipidir; gıda güvenliği sertifikası, tüketilebilirlik onayı veya yasal son tüketim tarihi üretmez. Görünüş, koku veya tek bir sıcaklık ölçümü mikrobiyolojik güvenliği kanıtlamaz.

Raf ömrü elma çeşidi/klonu, hasat olgunluğu, bahçe ve sezon, hasat hasarı, başlangıç kalite durumu, ambalaj, hava dolaşımı, depo sıcaklığı/nemi, etilen ve hastalık yükünden etkilenir. Normal soğuk depoda bile parti bazında farklılık olabilir.

Bu nedenle:
- Evrensel bir "Starking şu kadar gün dayanır" sabiti kullanılmaz.
- Sıcaklık-nem kayıtları tek başına raf ömrünü doğrulamaz.
- Kalibrasyon, aynı çeşit ve benzer hasat/ambalaj/depolama koşullarında toplanmış bağımsız partilerle yapılmalıdır.
- Kalite sınırı (ör. ticari sertlik alt sınırı veya kabul edilebilir çürüme oranı) araştırma protokolünde önceden tanımlanmalıdır.
- Model performansı ayrı partiler üzerinde test edilmeli; MAE ve tahmin aralığı raporlanmalıdır.
- Sensörler düzenli kalibre edilmeli; saat dilimi ve ölçüm aralığı tutarlı olmalıdır.

## Veritabanı
SQLite dosyası `agrotrack.db` ilk çalıştırmada otomatik oluşur. Tablolar:
- `batches`: ürün partileri
- `readings`: zaman damgalı sıcaklık/nem/konum/aşama kayıtları
- `quality_checks`: periyodik kalite ölçümleri
- `calibrations`: deneysel model parametreleri ve performans kayıtları

## Deneysel modelin yaklaşımı
Prototipte, her parti için zaman serisi ve kalite ölçümleri bir araya getirilir. Önceden tanımlanan kalite sınırına ulaşma zamanı "raf ömrü sonu" etiketi olarak kullanılır. Eğitim verisi yeterliyse basit bir regresyon modeli, parti başına özetlenmiş sıcaklık/nem maruziyeti ve başlangıç kalite değişkenlerinden kalan süreyi öğrenir.

Aynı partinin ölçümleri eğitim ve test kümelerine bölünmemelidir. Test ayrımı parti bazında yapılır; aksi halde veri sızıntısı ve olduğundan iyi performans riski vardır.

Bu ilk prototipte, yeterli sayıda bağımsız parti/olay yoksa model tahmini kapalı kalır.
