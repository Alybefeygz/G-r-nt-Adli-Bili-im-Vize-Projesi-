"""
Ön İşleme Fonksiyonları (İstek 4)
Bu modül, görüntü ön işleme fonksiyonlarını içerir.
"""

import cv2
import numpy as np


def apply_noise_removal(image, kernel_size=5):
    """
    OpenCV medianBlur kullanarak gürültü giderme

    medianBlur: Görüntüdeki gürültüyü azaltmak için median filtre uygular.
    Özellikle "salt and pepper" gürültüsü için etkilidir.

    Args:
        image: Numpy array (BGR formatında veya RGB)
        kernel_size: Median filtre kernel boyutu (tek sayı olmalı: 3, 5, 7, vb.)
                     Daha büyük değerler daha fazla gürültü giderir ama bulanıklık artar

    Returns:
        Gürültüsü giderilmiş görüntü (numpy array)

    Örnek:
        >>> img = cv2.imread('noisy_image.jpg')
        >>> clean_img = apply_noise_removal(img, kernel_size=5)
    """
    # Kernel size tek sayı olmalı
    if kernel_size % 2 == 0:
        kernel_size += 1
        print(f"⚠️  Kernel size çift sayı olamaz, {kernel_size} olarak ayarlandı")

    # medianBlur uygula
    denoised = cv2.medianBlur(image, kernel_size)

    return denoised


def apply_color_normalization(image):
    """
    Grayscale dönüşümü + Histogram Eşitleme ile renk normalizasyonu

    İşlem adımları:
    1. BGR → Grayscale dönüşümü (cv2.cvtColor)
    2. Histogram Eşitleme (cv2.equalizeHist) - Kontrast artırma
    3. Grayscale → BGR'a geri çevir (3 channel) - Model uyumluluğu için

    Args:
        image: Numpy array (BGR formatında)

    Returns:
        Normalize edilmiş görüntü (3 channel BGR, numpy array)

    Örnek:
        >>> img = cv2.imread('low_contrast.jpg')
        >>> normalized_img = apply_color_normalization(img)
    """
    # BGR → Grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Histogram Eşitleme (contrast enhancement)
    equalized = cv2.equalizeHist(gray)

    # Grayscale → BGR'a geri çevir (3 channel)
    # Model 3 channel beklediği için
    normalized_bgr = cv2.cvtColor(equalized, cv2.COLOR_GRAY2BGR)

    return normalized_bgr


def apply_both_preprocessing(image, noise_kernel_size=5):
    """
    Her iki ön işleme tekniğini de uygular (önce gürültü, sonra normalizasyon)

    Args:
        image: Numpy array (BGR formatında)
        noise_kernel_size: Gürültü giderme kernel boyutu

    Returns:
        İşlenmiş görüntü (numpy array)

    Örnek:
        >>> img = cv2.imread('test.jpg')
        >>> processed = apply_both_preprocessing(img, noise_kernel_size=5)
    """
    # 1. Gürültü giderme
    denoised = apply_noise_removal(image, kernel_size=noise_kernel_size)

    # 2. Renk normalizasyonu
    normalized = apply_color_normalization(denoised)

    return normalized


def preprocess_for_tensorflow(image):
    """
    TensorFlow/Keras için görüntü ön işleme wrapper

    TensorFlow tensor'ları numpy array'e çevirir, işler ve geri çevirir.

    Args:
        image: TensorFlow tensor veya numpy array

    Returns:
        İşlenmiş tensor/array
    """
    # Tensor → numpy (eğer TensorFlow tensor ise)
    if hasattr(image, 'numpy'):
        img_np = image.numpy()
    else:
        img_np = image

    # uint8 formatına çevir (0-255 aralığı)
    if img_np.max() <= 1.0:
        img_np = (img_np * 255).astype(np.uint8)
    else:
        img_np = img_np.astype(np.uint8)

    # Ön işleme uygula (gürültü giderme)
    processed = apply_noise_removal(img_np, kernel_size=5)

    # Float32'ye geri çevir (0-255 aralığında)
    processed = processed.astype(np.float32)

    return processed


def visualize_preprocessing(image_path, save_path=None):
    """
    Ön işleme sonuçlarını görselleştirir

    Args:
        image_path: Görüntü dosya yolu
        save_path: Karşılaştırma görselini kaydetme yolu (opsiyonel)
    """
    import matplotlib.pyplot as plt

    # Görüntüyü yükle
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Ön işlemeleri uygula
    denoised = apply_noise_removal(img)
    denoised_rgb = cv2.cvtColor(denoised, cv2.COLOR_BGR2RGB)

    normalized = apply_color_normalization(img)
    normalized_rgb = cv2.cvtColor(normalized, cv2.COLOR_BGR2RGB)

    both = apply_both_preprocessing(img)
    both_rgb = cv2.cvtColor(both, cv2.COLOR_BGR2RGB)

    # Görselleştirme
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    axes[0, 0].imshow(img_rgb)
    axes[0, 0].set_title('Orijinal Görüntü')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(denoised_rgb)
    axes[0, 1].set_title('Gürültü Giderme (medianBlur)')
    axes[0, 1].axis('off')

    axes[1, 0].imshow(normalized_rgb)
    axes[1, 0].set_title('Renk Normalizasyonu (Histogram Eşitleme)')
    axes[1, 0].axis('off')

    axes[1, 1].imshow(both_rgb)
    axes[1, 1].set_title('Her İkisi de (Gürültü + Normalizasyon)')
    axes[1, 1].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✅ Görselleştirme kaydedildi: {save_path}")

    plt.show()


# ==================== TEST KODU ====================
if __name__ == "__main__":
    """
    Bu modülü doğrudan çalıştırarak ön işleme fonksiyonlarını test edebilirsiniz.
    """
    import sys

    print("""
    ╔═══════════════════════════════════════════════════════════╗
    ║           ÖN İŞLEME FONKSİYONLARI TEST                   ║
    ╚═══════════════════════════════════════════════════════════╝
    """)

    # Test görüntüsü
    test_image_path = "../Image Manipulation Dataset/1.jpeg"

    if Path(test_image_path).exists():
        print(f"📸 Test görüntüsü: {test_image_path}")

        # Görüntüyü yükle
        img = cv2.imread(test_image_path)
        print(f"   - Boyut: {img.shape}")
        print(f"   - Veri tipi: {img.dtype}")

        # Ön işlemeleri test et
        print("\n🔧 Ön işlemeler uygulanıyor...")

        denoised = apply_noise_removal(img, kernel_size=5)
        print(f"✅ Gürültü giderme tamamlandı - Boyut: {denoised.shape}")

        normalized = apply_color_normalization(img)
        print(f"✅ Renk normalizasyonu tamamlandı - Boyut: {normalized.shape}")

        both = apply_both_preprocessing(img, noise_kernel_size=5)
        print(f"✅ Her ikisi de tamamlandı - Boyut: {both.shape}")

        # Görselleştirme
        print("\n📊 Görselleştirme oluşturuluyor...")
        visualize_preprocessing(test_image_path, save_path="preprocessing_comparison.png")

    else:
        print(f"❌ Test görüntüsü bulunamadı: {test_image_path}")
        print("   Lütfen geçerli bir görüntü yolu belirtin.")

    from pathlib import Path
