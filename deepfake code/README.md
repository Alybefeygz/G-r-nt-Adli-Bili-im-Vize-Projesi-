# 🎬 Deepfake Video Frame Extraction Tool

**Görüntü Adli Bilişimi - Vize Projesi**

Bu proje, deepfake ve gerçek videoları çerçevelere (frame) ayırarak, deepfake detection modelleri eğitmek için kullanılabilecek bir dataset oluşturur.

---

## 📋 İçindekiler

- [Özellikler](#-özellikler)
- [Kurulum](#-kurulum)
- [Kullanım](#-kullanım)
  - [Yerel Python](#1-yerel-python-kullanımı)
  - [Google Colab](#2-google-colab-kullanımı)
- [Proje Yapısı](#-proje-yapısı)
- [Ayarlar](#️-ayarlar)
- [Çıktılar](#-çıktılar)
- [Sorun Giderme](#-sorun-giderme)

---

## ✨ Özellikler

✅ **Otomatik Frame Extraction**: Her videodan istediğiniz sayıda frame çıkarır
✅ **Real/Fake Kategorilendirme**: Frameleri otomatik olarak klasörlerine ayırır
✅ **Eşit Aralıklı Örnekleme**: Videodan dengeli frame seçimi
✅ **Görselleştirme**: Çıkarılan framelerin önizlemesi
✅ **Google Colab Desteği**: Hem local hem de Colab'da çalışır
✅ **Detaylı İstatistikler**: İşlem sonrası özet rapor

---

## 🚀 Kurulum

### Gereksinimler

- Python 3.8+
- OpenCV
- TensorFlow
- NumPy
- Matplotlib

### Kurulum Adımları

```bash
# 1. Proje klasörüne gidin
cd "deepfake code"

# 2. Gerekli kütüphaneleri yükleyin
pip install -r requirements.txt

# 3. Klasör yapısını oluşturun
python setup_directories.py
```

---

## 📖 Kullanım

### 1️⃣ Yerel Python Kullanımı

#### Adım 1: Videoları Hazırlayın

Videolarınızı `../deepfake dataset/` klasörüne koyun:

```
deepfake dataset/
├── 1.mp4
├── 2.mp4
├── 3.mp4
├── 4.mp4
└── 5.mov
```

#### Adım 2: Video Etiketlerini Ayarlayın

`extract_frames.py` dosyasını açın ve `VIDEO_LABELS` dictionary'sini düzenleyin:

```python
VIDEO_LABELS = {
    '1.mp4': 'fake',   # Deepfake video
    '2.mp4': 'real',   # Gerçek video
    '3.mp4': 'fake',
    '4.mp4': 'real',
    '5.mov': 'fake'
}
```

#### Adım 3: Script'i Çalıştırın

```bash
python extract_frames.py
```

#### Çıktı Örneği:

```
╔═══════════════════════════════════════════════════════════╗
║       DEEPFAKE VIDEO FRAME EXTRACTION TOOL               ║
║       Görüntü Adli Bilişimi - Vize Projesi              ║
╚═══════════════════════════════════════════════════════════╝

✅ Klasör yapısı oluşturuldu:
   - Real: ../data/video_dataset/real
   - Fake: ../data/video_dataset/fake

============================================================
FRAME EXTRACTION BAŞLADI
============================================================

📹 İşleniyor: 1.mp4 (FAKE)
   ✅ 10 frame çıkarıldı

📹 İşleniyor: 2.mp4 (REAL)
   ✅ 10 frame çıkarıldı

...

============================================================
İŞLEM TAMAMLANDI - İSTATİSTİKLER
============================================================
📊 Toplam Video: 5
🎞️  Toplam Frame: 50
   ├─ Real: 20
   └─ Fake: 30
============================================================
```

---

### 2️⃣ Google Colab Kullanımı

#### Adım 1: Notebook'u Açın

1. `deepfake_extraction_colab.ipynb` dosyasını Google Colab'a yükleyin
2. Veya doğrudan GitHub'dan açın

#### Adım 2: Videoları Drive'a Yükleyin

```
Google Drive/
└── MyDrive/
    └── deepfake_dataset/
        ├── 1.mp4
        ├── 2.mp4
        ├── 3.mp4
        ├── 4.mp4
        └── 5.mov
```

#### Adım 3: Path'leri Güncelleyin

Notebook'taki ayarlar bölümünü düzenleyin:

```python
SOURCE_FOLDER = "/content/drive/MyDrive/deepfake_dataset"
OUTPUT_BASE = "/content/drive/MyDrive/data/video_dataset"
```

#### Adım 4: Hücreleri Sırayla Çalıştırın

1. ✅ Kütüphaneleri yükle
2. ✅ Google Drive'ı mount et
3. ✅ Ayarları yapılandır
4. ✅ Fonksiyonları tanımla
5. ✅ Frame extraction'ı çalıştır
6. ✅ Sonuçları görselleştir

---

## 📁 Proje Yapısı

```
Vize Proje/
├── deepfake dataset/              # 📹 Kaynak Videolar
│   ├── 1.mp4
│   ├── 2.mp4
│   ├── 3.mp4
│   ├── 4.mp4
│   └── 5.mov
│
├── deepfake code/                 # 💻 Kodlar
│   ├── extract_frames.py         # Ana Python script
│   ├── deepfake_extraction_colab.ipynb  # Colab notebook
│   ├── setup_directories.py      # Klasör oluşturma utility
│   ├── requirements.txt          # Gereksinimler
│   └── README.md                 # Bu dosya
│
└── data/                          # 📊 Çıktılar
    └── video_dataset/
        ├── real/                  # Gerçek video frameleri
        │   ├── 2_frame_000.jpg
        │   ├── 2_frame_001.jpg
        │   └── ...
        └── fake/                  # Deepfake video frameleri
            ├── 1_frame_000.jpg
            ├── 1_frame_001.jpg
            └── ...
```

---

## ⚙️ Ayarlar

### `extract_frames.py` İçindeki Ayarlar

```python
# Video etiketleri (hangi video real/fake?)
VIDEO_LABELS = {
    '1.mp4': 'fake',
    '2.mp4': 'real',
    # ...
}

# Her videodan çıkarılacak frame sayısı
NUM_FRAMES_PER_VIDEO = 10

# Çıktı formatı (jpg, png)
FRAME_FORMAT = 'jpg'
```

### Path Ayarları

```python
SOURCE_FOLDER = "../deepfake dataset"  # Video klasörü
OUTPUT_BASE = "../data/video_dataset"  # Çıktı klasörü
```

---

## 📤 Çıktılar

### Frame Dosya İsimlendirmesi

```
{video_name}_frame_{index}.jpg
```

**Örnekler:**
- `1_frame_000.jpg` → 1.mp4 videosunun ilk frame'i
- `2_frame_009.jpg` → 2.mp4 videosunun 10. frame'i

### Görselleştirme

Script, `frame_samples.png` adında bir görselleştirme dosyası oluşturur:

```
┌─────────────────────────────────────┐
│  Frame Örnekleri: Real vs Fake      │
├─────────────────────────────────────┤
│  Real #1  │ Real #2  │ Real #3 ...  │
│  Fake #1  │ Fake #2  │ Fake #3 ...  │
└─────────────────────────────────────┘
```

---

## 🛠️ Sorun Giderme

### Video Açılamıyor

```
❌ HATA: Video açılamadı - 1.mp4
```

**Çözüm:**
- Video dosyasının mevcut olduğunu kontrol edin
- Video formatının desteklendiğinden emin olun (mp4, mov, avi)
- Dosya yolunu kontrol edin

### Klasör Bulunamadı

```
❌ Video bulunamadı: 1.mp4
```

**Çözüm:**
1. `setup_directories.py` script'ini çalıştırın
2. Videoları doğru klasöre koyun
3. Path'leri kontrol edin

### Frame Çıkartılamıyor

```
⚠️ Frame 150 okunamadı
```

**Çözüm:**
- Video bozuk olabilir
- Codec desteği eksik olabilir
- FFmpeg kurulumunu kontrol edin

### Google Colab'da Drive Mount Hatası

```
❌ Drive mount başarısız
```

**Çözüm:**
1. Drive izni verin
2. `/content/drive` path'ini kontrol edin
3. Notebook'u yeniden başlatın

---

## 📊 Örnek Sonuç

5 video (1-5) için beklenen çıktı:

| Kategori | Video Sayısı | Frame/Video | Toplam Frame |
|----------|--------------|-------------|--------------|
| Real     | 2            | 10          | 20           |
| Fake     | 3            | 10          | 30           |
| **Toplam** | **5**      | **10**      | **50**       |

---

## 📝 Notlar

1. **Video Etiketleme**: `VIDEO_LABELS` dictionary'sini doğru doldurun!
2. **Frame Sayısı**: Video çok kısa ise, mevcut tüm frameler alınır
3. **Performans**: Büyük videolar için işlem uzun sürebilir
4. **Disk Alanı**: Her frame ~100-500KB yer kaplar

---

## 🎯 Sonraki Adımlar

Bu frameleri kullanarak yapabilecekleriniz:

1. 🤖 **CNN Modeli Eğitimi**: Deepfake detection için
2. 📊 **Veri Analizi**: Frame özelliklerini inceleyin
3. 🔍 **Özellik Çıkarımı**: Face landmarks, artifacts vb.
4. 🧪 **Transfer Learning**: Pre-trained modeller kullanın

---

## 📧 İletişim

**Proje:** Görüntü Adli Bilişimi Vize Projesi
**Konu:** Deepfake Video Frame Extraction

---

## 📄 Lisans

Bu proje eğitim amaçlı oluşturulmuştur.

---

**Son Güncelleme:** 2025-11-15
**Versiyon:** 1.0.0
