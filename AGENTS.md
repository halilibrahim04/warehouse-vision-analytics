# Proje Kuralları (AGENTS.md)

## 1. Proje Tanımı
Bu depo, sabit kamera görüntülerinde (depo, fabrika İSG ve perakende alanları) çoklu nesne tespiti, kimlik korumalı izleme (MOT), sayım, poligon tabanlı bölge ihlali (ROI) ve bekleme süresi (dwell time) analizi yapan modüler bir video analitik sistemidir.

## 2. Mimari ve Kodlama Kuralları
- Tüm kaynak kodu `src/` altında modüler paketler halinde kurun. Dedektör, takipçi, geometri/ROI motoru, bekleme süresi durum makinesi, loglama ve sunum arayüzü birbirinden bağımsız çalışmalıdır.
- Ana iş mantığını `.ipynb` dosyalarına yazmayın. Notebook dosyaları yalnızca uzak GPU çalıştırıcısı olarak görev yapar.
- Kamera kaynakları, poligon koordinatları, sınıf filtreleri, takipçi parametreleri ve ihlal eşikleri koda gömülmez. Tüm parametreler `configs/*.yaml` dosyalarından okunur.
- Fonksiyonlarda tip ipuçları (type hints) ve modüller arasında açık veri sözleşmeleri (dataclass veya Pydantic) kullanın.

## 3. Ortam ve Kalite Kapıları
- Python bağımlılıklarını yerel `.venv` sanal ortamında izole edin.
- Her anlamlı kod değişikliği sonrası `ruff check .`, `ruff format --check .` ve `pytest` komutlarını çalıştırın. Lint veya testten geçmeyen değişiklik tamamlanmış sayılmaz.
- Büyük veri dosyalarını, videoları (`.mp4`, `.avi`), model ağırlıklarını (`.pt`, `.onnx`) ve ham çıktıları Git deposuna eklemeyin.

## 4. Yerel CPU ve Colab GPU Ayrımı
- Geliştirme, birim testleri ve mantık doğrulaması yerel CPU üzerinde sentetik takip verileriyle veya 5-15 saniyelik kısa örnek kesitlerle yapılır.
- Ağır çıkarım, toplu AI City Challenge değerlendirmesi ve ince ayar (fine-tuning) işlemleri `notebooks/colab_runner.ipynb` üzerinden GPU ortamında çalıştırılır.
- Kod aktarımı GitHub, veri ve çıktı depolaması Google Drive üzerinden yürür. Mutlak yerel dosya yollarını koda sabitlemeyin.

## 5. Ajan Çalışma Disiplini
- Plan modunda veya açık onay olmadan yeni kod dosyası oluşturmayın ve mevcut dosyaları değiştirmeyin.
- İlerlemeyi fazlara bölün. Her faz sonunda yapılan değişiklikleri, çalıştırılan doğrulama komutlarını ve test çıktılarını raporlayın.
- Projeye yeni harici paket eklemeden önce kısa gerekçesini belirtin.