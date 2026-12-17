# Edgebench | Windows 11 hızlı başlangıç

İlk deneyde aynı YOLO11n modelini 320×320 ve 640×640 girişlerle karşılaştıracaksın. Örnek rapordaki sonuçlar bir bulut CPU’suna ait. Kendi bilgisayarında oluşan raporlar ayrı kaydedilir.

## Önce raporu incele

`docs/example/report.html` dosyasını tarayıcıda aç. Sağ üstteki listeden çözünürlüğü değiştir. Grafikte her nokta bir model çağrısını temsil eder. Kesikli turuncu çizgi P95 değeridir. Çağrıların yaklaşık yüzde 95’i bu sürede veya daha kısa sürede tamamlanır.

## Bilgisayarında çalıştır

1. GitHub üzerinden indirdiysen arşivi çıkarıp `projects/edge-ai-benchmark` klasörünü aç. Bu klasörü kısa bir yola taşıyabilirsin. Örneğin `C:\edgebench`. Dosyaları ZIP’in içinden çalıştırma.
2. Windows için 64 bit [Python 3.12](https://www.python.org/downloads/windows/) ve güncel NVIDIA sürücüsü kullan. Bilgisayarı prize tak. Yüksek GPU yükü oluşturan programları kapat.
3. `start-windows.cmd` dosyasını aç. **2** seçeneği aynı oturumda CPU ve CUDA sonuçlarını ölçer. **1** yalnızca CPU’yu ölçer. Kurulum kullanıcı klasöründeki mevcut Python paketlerini değiştirmeden proje içinde ayrı ortam oluşturur.
4. İlk kurulum internet bağlantısı gerektirir. GPU paketlerinin indirilmesi birkaç GB yer ve zaman alabilir. Betik modeli indirir, dosya özetini kontrol eder, iki ONNX dosyasını üretir ve ölçüme başlar.
5. Rapor tarayıcıda açılır. Sonuçların `runs` altında ayrı klasördedir. Kendi raporunda iki çözünürlüğün her biri için CPU ve CUDA satırları beklenir. En hızlı sonucu seçmeden önce P95 değerine bak.

## Bir sorun çıkarsa

- **Python bulunamadı** uyarısı için PowerShell’de `py -3.12 --version` komutunu kontrol et.
- **CUDAExecutionProvider unavailable** görülürse `nvidia-smi` ve `.\.venv-gpu\Scripts\python.exe -m edgebench --list` komutlarının çıktılarına bak. GPU kurulumu çözülene kadar 1 ile CPU ölçümü alabilirsin. GPU isteği otomatik olarak CPU sonucuna dönüşmez.
- İndirme başarısızsa bağlantıyı kontrol et. Model özeti uyuşmazsa dosyayı yükleme. Resmî kaynağı ve sürümü kontrol et.
- Kurulum tamamlandıktan sonra Chromium tabanlı bir tarayıcıda rapor açılmıyorsa son sonuç klasöründeki `report.html` dosyasını doğrudan aç.

## İkinci deney

İlk test başarılı olunca aynı klasörde PowerShell açıp GPU ortamında sıralamayı ters çevir.

```powershell
.\.venv-gpu\Scripts\python.exe -m edgebench --backends cuda cpu --warmup 30 --runs 300 --label "Laptop - AC power" --open
```

30 FPS için kare başına toplam süre yaklaşık 33,33 ms. Model dışındaki adımları da hesaba kat. Bu test kamerayı, görüntü hazırlamayı ve sonuç çizimini ölçmez. `results.json` dosyasını yeni ölçümle karşılaştırmak için sakla.
