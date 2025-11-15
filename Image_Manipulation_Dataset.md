2. Veri Seti (Görüntü Manipülasyonu - 30 Adet) için Promptlar
İstek 3: Görüntü Veri Setini Hazırlama "Senin 'manipulation_images' klasöründe bulunan 30 adet görüntüyü, 'Real' (Orijinal) ve 'Fake' (Manipüle) olarak ayırdığını varsayıyorum. Bu görselleri data/image_dataset/real/ ve data/image_dataset/fake/ klasörlerine kopyalayan bir shutil komutu yaz."

(Not: Eğer bu 30 görseli henüz 'real' ve 'fake' olarak ayırmadıysan, önce bunu manuel yapman gerekir.)

Projenin Ortak Kod Promptları (Tüm Veri Setleri İçin)
İstek 4: Ön İşleme (Preprocessing) Fonksiyonları "Raporun 'İstenilenler' (Madde 2) listesi için iki adet Python fonksiyonu tanımla:

apply_noise_removal(image): OpenCV'nin medianBlur fonksiyonunu (gürültü giderme) kullanarak görüntüyü işlesin.

apply_color_normalization(image): OpenCV'nin cvtColor (BGR2GRAY) ve equalizeHist fonksiyonlarını (Histogram Eşitleme) kullanarak görüntüyü işlesin."

İstek 5: CNN Model Mimarisi "TensorFlow ve Keras kullanarak 'Gerçek' ve 'Sahte' görüntüleri sınıflandırmak için basit bir CNN (Evrişimli Sinir Ağı) modeli tanımla. Model, 256x256x3 boyutunda görselleri kabul etsin ve sonunda 'Accuracy' (Doğruluk) metriğini ölçsün."

İstek 6: Veri Yükleme ve Eğitim Akışı Fonksiyonu "Projenin ana deney (Madde 4) fonksiyonunu yaz. Bu fonksiyon şu parametreleri almalı: dataset_path (veri yolu) ve use_preprocessing (True/False).

Fonksiyon, Keras'ın image_dataset_from_directory aracını kullanarak dataset_path içindeki verileri yüklemeli.

Eğer use_preprocessing bayrağı True ise, 'İstek 4'teki ön işleme fonksiyonlarından birini (örn: gürültü giderme) tüm verilere (dataset map) uygulamalı.

Veri setini Eğitim (%80) ve Test (%20) olarak ayırmalı.

'İstek 5'teki CNN modelini bu veriyle eğitmeli.

Son olarak, modelin test seti üzerindeki 'doğruluk' (accuracy) sonucunu döndürmeli."

İstek 7: Deneyleri Çalıştırma ve Sonuç Alma "Tüm deneyleri çalıştıracak ve 'Bulgular' tablosu için sonuçları üretecek son kod bloğunu yaz:

Deney 1 (Baseline): 'İstek 6'daki fonksiyonu 'video_dataset' yolu ile ve use_preprocessing=False ile çalıştır. Sonucu (Doğruluğu) yazdır.

Deney 2 (Ön İşlemeli): 'İstek 6'daki fonksiyonu 'video_dataset' yolu ile ve use_preprocessing=True ile çalıştır. Sonucu yazdır.

Deney 3 (Baseline): 'İstek 6'daki fonksiyonu 'image_dataset' yolu ile ve use_preprocessing=False ile çalıştır. Sonucu yazdır.

Deney 4 (Ön İşlemeli): 'İstek 6'daki fonksiyonu 'image_dataset' yolu ile ve use_preprocessing=True ile çalıştır. Sonucu yazdır."