# 🖼️ Image Manipulation Detection with CNN

**Görüntü Adli Bilişimi - Vize Projesi**

Bu proje, CNN (Convolutional Neural Network) kullanarak görüntü manipülasyonu tespiti yapar. Hem video frameler hem de manipüle edilmiş görüntüler üzerinde eğitim yapılır ve ön işleme tekniklerinin etkisi değerlendirilir.

---

## 📋 İçindekiler

- [Özellikler](#-özellikler)
- [Proje Yapısı](#-proje-yapısı)
- [Kurulum](#-kurulum)
- [Kullanım](#-kullanım)
- [İstekler ve Karşılıkları](#-istekler-ve-karşılıkları)
- [Deneyler](#-deneyler)
- [Sonuçlar](#-sonuçlar)

---

## ✨ Özellikler

✅ **İstek 3**: Görüntü dataset'ini real/fake olarak ayırma (shutil)
✅ **İstek 4**: Ön işleme fonksiyonları (Gürültü giderme + Histogram eşitleme)
✅ **İstek 5**: CNN model mimarisi (256x256x3, binary classification, accuracy)
✅ **İstek 6**: Veri yükleme ve eğitim fonksiyonu (image_dataset_from_directory, %80/%20 split)
✅ **İstek 7**: 4 farklı deney (Video/Image × Baseline/Preprocessed)

---

## 📁 Proje Yapısı

```
Vize Proje/
├── Image Manipulation Dataset/     # 📸 Kaynak Görseller (30 adet)
│   ├── 1.jpeg, 2.jpeg, ..., 30.png
│
├── image manipulation code/        # 💻 Kodlar
│   ├── prepare_dataset.py          # İstek 3: Dataset hazırlama
│   ├── preprocessing.py            # İstek 4: Ön işleme fonksiyonları
│   ├── cnn_model.py                # İstek 5: CNN model mimarisi
│   ├── train_and_evaluate.py      # İstek 6: Eğitim fonksiyonu
│   ├── run_experiments.py         # İstek 7: Tüm deneyleri çalıştırma
│   ├── manipulation_detection_colab.ipynb  # Google Colab notebook
│   ├── requirements.txt
│   └── README.md                   # Bu dosya
│
└── data/
    ├── image_dataset/              # İşlenmiş görseller
    │   ├── real/                   # Orijinal görseller
    │   └── fake/                   # Manipüle görseller
    └── video_dataset/              # Video frameleri (önceki projeden)
        ├── real/
        └── fake/
```

---

## 🚀 Kurulum

### Gereksinimler

- Python 3.8+
- TensorFlow 2.13+
- OpenCV
- NumPy, Pandas, Matplotlib

### Kurulum Adımları

```bash
# 1. Proje klasörüne gidin
cd "image manipulation code"

# 2. Kütüphaneleri yükleyin
pip3 install -r requirements.txt
```

---

## 📖 Kullanım

### 🔄 Tam İşlem Akışı

#### **Adım 1: Dataset Hazırlama (İstek 3)**

```bash
python prepare_dataset.py
```

**Ne yapar?**
- `IMAGE_LABELS` dictionary'sine göre görüntüleri kategorize eder
- Real görüntüleri `../data/image_dataset/real/` klasörüne kopyalar
- Fake görüntüleri `../data/image_dataset/fake/` klasörüne kopyalar

**ÖNEMLI:** `prepare_dataset.py` içindeki `IMAGE_LABELS` dictionary'sini düzenleyin!

```python
IMAGE_LABELS = {
    '1.jpeg': 'fake',   # Manipüle görüntü
    '2.jpeg': 'real',   # Orijinal görüntü
    # ... diğer görüntüler
}
```

---

#### **Adım 2: Ön İşleme Test (İstek 4) - Opsiyonel**

```bash
python preprocessing.py
```

**Ne yapar?**
- `apply_noise_removal()`: medianBlur ile gürültü giderme
- `apply_color_normalization()`: Histogram eşitleme
- Test görüntüsü üzerinde ön işleme uygular
- Karşılaştırma görseli oluşturur: `preprocessing_comparison.png`

---

#### **Adım 3: Model Testi (İstek 5) - Opsiyonel**

```bash
python cnn_model.py
```

**Ne yapar?**
- CNN model mimarisini oluşturur
- Model özetini gösterir
- Dummy data ile test prediction yapar
- Model mimarisini görselleştirir: `cnn_architecture.png`

---

#### **Adım 4: Tek Deney Testi (İstek 6) - Opsiyonel**

```bash
python train_and_evaluate.py
```

**Ne yapar?**
- Image dataset'i ile baseline deney yapar
- 5 epoch eğitim (test için)
- Accuracy ve loss grafiği oluşturur

---

#### **Adım 5: TÜM DENEYLERİ ÇALIŞTIR (İstek 7)**

```bash
python run_experiments.py
```

**Ne yapar?**
- 4 farklı deney kombinasyonunu çalıştırır:
  1. Video Dataset (Baseline)
  2. Video Dataset (Ön İşlemeli)
  3. Image Dataset (Baseline)
  4. Image Dataset (Ön İşlemeli)
- Sonuçları `experiment_results.csv` dosyasına kaydeder
- Her deney için eğitim grafiği oluşturur
- Bulgular tablosunu ekrana yazdırır

---

### 🌐 Google Colab Kullanımı

1. `manipulation_detection_colab.ipynb` dosyasını Google Colab'a yükleyin
2. Videoları ve görüntüleri Google Drive'a yükleyin
3. Notebook'taki path'leri düzenleyin:
   ```python
   SOURCE_IMAGES = "/content/drive/MyDrive/Image_Manipulation_Dataset"
   OUTPUT_BASE = "/content/drive/MyDrive/data"
   ```
4. Hücreleri sırayla çalıştırın

---

## 📝 İstekler ve Karşılıkları

### İstek 3: Görüntü Veri Setini Hazırlama

**Dosya:** `prepare_dataset.py`

```python
# shutil kullanarak kopyalama
shutil.copy2(source_path, dest_path)
```

**Çıktı:**
```
data/image_dataset/
├── real/ (örn: 15 görüntü)
└── fake/ (örn: 14 görüntü)
```

---

### İstek 4: Ön İşleme Fonksiyonları

**Dosya:** `preprocessing.py`

#### 1. Gürültü Giderme
```python
def apply_noise_removal(image):
    return cv2.medianBlur(image, kernel_size=5)
```

#### 2. Renk Normalizasyonu
```python
def apply_color_normalization(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    equalized = cv2.equalizeHist(gray)
    return cv2.cvtColor(equalized, cv2.COLOR_GRAY2BGR)
```

---

### İstek 5: CNN Model Mimarisi

**Dosya:** `cnn_model.py`

**Mimari:**
```
Input (256x256x3)
↓
Conv2D(32) + MaxPool + Dropout
↓
Conv2D(64) + MaxPool + Dropout
↓
Conv2D(128) + MaxPool + Dropout
↓
Dense(256) + Dropout
↓
Dense(128) + Dropout
↓
Output(1, sigmoid)  # Binary classification
```

**Compile:**
```python
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']  # ✅ Accuracy metriği
)
```

---

### İstek 6: Veri Yükleme ve Eğitim

**Dosya:** `train_and_evaluate.py`

**Fonksiyon İmzası:**
```python
def train_and_evaluate(dataset_path, use_preprocessing=False):
    # 1. image_dataset_from_directory ile veri yükleme
    # 2. Ön işleme (opsiyonel)
    # 3. Train/Test split (%80/%20)
    # 4. Model eğitimi
    # 5. Test accuracy döndürme
```

---

### İstek 7: Deneyleri Çalıştırma

**Dosya:** `run_experiments.py`

**4 Deney:**

| Deney | Dataset | Preprocessing |
|-------|---------|---------------|
| 1     | Video   | Hayır         |
| 2     | Video   | Evet          |
| 3     | Image   | Hayır         |
| 4     | Image   | Evet          |

---

## 🧪 Deneyler

### Deney Ayarları

```python
EPOCHS = 15
BATCH_SIZE = 32
IMAGE_SIZE = (256, 256)
```

### Beklenen Çıktı

```
╔═══════════════════════════════════════════════════════════╗
║                  BULGULAR TABLOSU                        ║
╚═══════════════════════════════════════════════════════════╝

  Deney      Dataset  Preprocessing  Accuracy    Loss
 Deney 1     Video         Hayır       0.8250    0.4123
 Deney 2     Video         Evet        0.8750    0.3456
 Deney 3     Image         Hayır       0.7500    0.5234
 Deney 4     Image         Evet        0.8100    0.4567
```

---

## 📊 Sonuçlar

### Çıktı Dosyaları

1. **experiment_results.csv** - Bulgular tablosu
2. **experiment_results.json** - Detaylı sonuçlar (tarih, süre, vb.)
3. **deney1_video_baseline_history.png** - Eğitim grafiği (Deney 1)
4. **deney2_video_preprocessed_history.png** - Eğitim grafiği (Deney 2)
5. **deney3_image_baseline_history.png** - Eğitim grafiği (Deney 3)
6. **deney4_image_preprocessed_history.png** - Eğitim grafiği (Deney 4)

---

## ⚙️ Ayarlar ve Özelleştirme

### Dataset Etiketleme

`prepare_dataset.py` dosyasında:

```python
IMAGE_LABELS = {
    '1.jpeg': 'fake',   # 👈 Burası özelleştirilmeli
    '2.jpeg': 'real',
    # ...
}
```

### Eğitim Parametreleri

`run_experiments.py` dosyasında:

```python
EPOCHS = 15          # Epoch sayısı
BATCH_SIZE = 32      # Batch boyutu
IMAGE_SIZE = (256, 256)  # Görüntü boyutu
```

### Ön İşleme Seçimi

`preprocessing.py` dosyasında kernel_size ayarlanabilir:

```python
apply_noise_removal(image, kernel_size=5)  # 3, 5, 7, vb.
```

---

## 🛠️ Sorun Giderme

### 1. Dataset Bulunamadı

```
❌ Dataset bulunamadı: ../data/image_dataset
```

**Çözüm:** `prepare_dataset.py` script'ini çalıştırın.

---

### 2. Video Dataset Eksik

```
❌ Video Dataset bulunamadı
```

**Çözüm:** Önce video frame extraction projesini çalıştırın:
```bash
cd "../deepfake code"
python extract_frames.py
```

---

### 3. Görüntü Etiketleme Hatası

```
❌ Görüntü bulunamadı: 1.jpeg
```

**Çözüm:**
- Kaynak klasör yolunu kontrol edin
- Görüntü dosya isimlerini kontrol edin
- `IMAGE_LABELS` dictionary'sini güncelleyin

---

### 4. TensorFlow GPU Hatası

**Çözüm:** CPU moduna geçin veya GPU driver'ları güncelleyin.

---

## 📚 Teknik Detaylar

### Model Parametreleri

- **Toplam Parametre:** ~5-10M (model boyutuna göre)
- **Input Shape:** (256, 256, 3)
- **Output:** Binary classification (0=Real, 1=Fake)
- **Activation:** ReLU (hidden), Sigmoid (output)
- **Optimizer:** Adam
- **Loss:** Binary Crossentropy

### Dataset Split

- **Training:** %80
- **Testing:** %20
- **Shuffle:** Evet (seed=42)

### Ön İşleme Pipeline

```
Original Image (BGR, uint8)
↓
Noise Removal (medianBlur, kernel=5)
↓
Color Normalization (Histogram Equalization)
↓
Normalization (0-255 → 0-1)
↓
Model Input (float32)
```

---

## 🎯 Projeyi Tamamlama Checklist

- [ ] `prepare_dataset.py` ile image dataset hazırlandı
- [ ] `preprocessing.py` test edildi
- [ ] `cnn_model.py` model mimarisi kontrol edildi
- [ ] `run_experiments.py` ile tüm deneyler çalıştırıldı
- [ ] `experiment_results.csv` oluşturuldu
- [ ] Eğitim grafikleri kaydedildi
- [ ] Sonuçlar raporuna eklendi

---

## 📧 İletişim

**Proje:** Görüntü Adli Bilişimi Vize Projesi
**Konu:** Image Manipulation Detection with CNN

---

## 📄 Notlar

1. **Küçük Dataset**: 30 görüntü az olduğu için overfitting riski yüksek
2. **Data Augmentation**: Daha iyi sonuçlar için `build_augmented_cnn_model()` kullanılabilir
3. **Transfer Learning**: VGG16, ResNet gibi pre-trained modeller denenebilir
4. **Hyperparameter Tuning**: Epoch, batch size, learning rate optimize edilebilir

---

**Son Güncelleme:** 2025-11-15
**Versiyon:** 1.0.0
