# Pusula — LGS Adaptif Çalışma Koçu

Milestone 1–3 için çalışan web prototipi. Python + Flask arka uç, HTML/CSS/JavaScript arayüz, Milestone 3'ten alınan gerçek XGBoost modelleri.

## Colab ile açma ve hocaya teslim

1. `LGS_Web_Sitesi_Colab.ipynb` dosyasını Google Colab'a yükleyin (Dosya → Not defteri yükle).
2. CPU çalışma ortamı yeterli. Hücreleri yukarıdan aşağı çalıştırın; son hücre isteğe bağlı kaynak indirmedir.
3. “Web sitesini aç” hücresi siteyi notebook içinde gösterir ve ayrı pencere bağlantısı verir.
4. Hocaya notebook dosyasını veya kendi Drive'ınıza kaydettiğiniz notebook'un paylaşım bağlantısını gönderin. Öğretmen kendi oturumunda hücreleri çalıştırabilir.
5. Colab oturumu kapanınca site durur; bu bir kalıcı barındırma bağlantısı değildir. Yeniden açmak için hücreleri tekrar çalıştırın.

Notebook bütün kaynakları okunabilir hücrelerde içerir; sentetik CSV sıkıştırılmış olarak gömülüdür. Ek yükleme, ngrok hesabı veya API anahtarı gerekmez. İlk kurulum için internet gerekir. Google Colab hesabınızda doğrudan çalıştırma bu teslim sırasında yapılmadı; yerel Python sunucusu ve tarayıcı akışı test edildi.

Colab bağlantı yöntemi: https://github.com/googlecolab/colabtools/blob/main/google/colab/output/_util.py

## Bilgisayarda çalıştırma

Python 3.12 ile doğrulandı. Bu klasörde terminal açın:

```sh
python -m pip install -r requirements.txt
python app.py
```

Tarayıcı: http://127.0.0.1:5000

Test: `python -m unittest test_app -v`

## Dosyalar

- `engine.py`: M3 veri temizleme, %64/%16/%20 öğrenci ayrımı, sınıflandırma, regresyon, eşik seçimi ve planlayıcı.
- `app.py`: arayüz ve model arasındaki Flask API; sunucuda net/hedef doğrulama.
- `static/index.html`: altı ekran; `style.css`: duyarlı tasarım; `app.js`: etkileşimler ve CSV dışa aktarma.
- `temizlenmis_lgs_verisi.csv`: kaynak notebook'un Drive bağlantısından alınan 1.000 öğrencilik sentetik veri. Gerçek çocuk verisi eklemeyin.
- `test_app.py`: 150 öğrenci/hedef kombinasyonu, planlayıcı uç durumları, geçersiz girdi ve güncelleme testleri.

## Sunumda gösterilecek akış

1. Genel bakışta bir demo öğrenci seçin; ders netleri ve model destek önerilerini gösterin.
2. Haftalık planı açın: 45 dk çalışma + 15 dk mola, 20.00–22.00 dinlenme ve 0 kısıt ihlalini gösterin.
3. Demo OGR0123 için Matematik, Türkçe ve Fen netlerini 18 yapın. Planı güncelleyin; yerel testte 1,50 saat yeniden dağıtıldı.
4. Veli raporunu ve CSV indirmeyi gösterin. PDF için Yazdır → PDF olarak kaydet seçin.
5. Model ve sonuçlar ekranında test metriklerini ve kapsam sınırlarını açıklayın.

## Milestone eşlemesi ve dürüst kapsam

M1 ürün ihtiyacını, UC1–UC5 akışını ve korunan dinlenmeyi tanımlar. M2 dört ders/konu düzeyinde PoC ve arayüz taslağıdır. M3 altı ders/ders düzeyinde model hattına geçmiştir. Web sitesi M3'ü kullanır; bu farklılığı gizlemez. Model, konu bazlı uzmanlık veya gelecek sınav başarısı ölçmüyor.

Sınıflandırmada hedef dersin kendi net ve konu kolonları dışarıda bırakılır. Bu yüzden gözlenen net yüksek olsa bile model o derse destek önerebilir. Yeni testte yalnızca ders netleri değişir; geçmiş konu ölçümleri sabit kalır. Regresyon ders netlerini kullanmadığından yalnızca net güncellemek tahmini toplamı değiştirmez. Model hatası ekranda açıkça gösterilir. Bu tasarım kaynak M3'e sadık bir prototiptir; gerçek kullanımdan önce veri ve model tasarımı yeniden değerlendirilmelidir.

Kaynak önerileri M2'deki gibi örnek çalışma tarifleridir; gerçek yayın bağlantıları veya eğitilmiş öneri modeli yoktur. Planlayıcı deterministiktir, AI olarak sunulmaz. Öğrenci değişimi/sayfa yenileme düzenlemeleri sıfırlar. Kalıcı kullanıcı hesapları, veritabanı, gerçek öğrenci bilgisi toplama, OCR ve öğretmen paneli yoktur. Veli raporu ilerleme uydurmaz; planlanan süreleri özetler.

## Doğrulama sonuçları

Yerel çalıştırma: Reg-B2 MAE 13,58; XGBoost MAE 13,07, RMSE 15,76, R² 0,39. Modelin Reg-B2'ye göre iyileşmesi yaklaşık %3,8; M1'in %10 hedefi karşılanmadı. M3'ün 1,50 saat yeniden dağıtım örneği 2 saat hedefinin altındadır. Gerçek test metrikleri her açılışta yeniden hesaplanır; sahte başarı oranı yazılmaz.

150 demo öğrenci/hedef senaryosu: 0 okul/uyku/dinlenme/günlük limit ihlali. Tarayıcıda ana ekran, deneme güncelleme ve haftalık plan doğrulandı. Colab'ın kendi oturum/proxy davranışı kullanıcı hesabında ayrıca denenmelidir.

## Yapay zekâ desteği beyanı

Bu web arayüzü, Flask entegrasyonu, testler ve Colab paketlemesi OpenAI Codex desteğiyle hazırlanmıştır. M3 model kodu ekip tarafından sağlanan notebook'tan uyarlanmıştır. Ekip teslimden önce kodu incelemeli, kendi Colab oturumunda çalıştırmalı ve dersin beyan kurallarına uygun biçimde bu katkıyı belirtmelidir.
