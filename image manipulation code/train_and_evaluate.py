"""
Veri Yükleme ve Eğitim Fonksiyonu (İstek 6)
Bu modül, dataset yükleme, eğitim ve değerlendirme işlemlerini gerçekleştirir.
"""

import tensorflow as tf
from tensorflow import keras
import numpy as np
import cv2
from pathlib import Path
import matplotlib.pyplot as plt

# Kendi modüllerimiz
from cnn_model import build_cnn_model, build_augmented_cnn_model
from preprocessing import apply_noise_removal, apply_color_normalization


def train_and_evaluate(dataset_path, use_preprocessing=False, epochs=10, batch_size=32,
                       image_size=(256, 256), verbose=1):
    """
    Ana deney fonksiyonu (İstek 6)

    Bu fonksiyon:
    1. Dataset'i yükler (image_dataset_from_directory)
    2. Ön işleme uygular (opsiyonel)
    3. Train/Test split yapar (%80/%20)
    4. CNN modelini eğitir
    5. Test accuracy döndürür

    Args:
        dataset_path: Dataset klasörü (real/ ve fake/ alt klasörleri içermeli)
        use_preprocessing: Ön işleme uygulanacak mı? (True/False)
        epochs: Eğitim epoch sayısı
        batch_size: Batch boyutu
        image_size: Görüntü boyutu (tuple)
        verbose: Detay seviyesi (0: sessiz, 1: normal, 2: detaylı)

    Returns:
        dict: {
            'test_accuracy': float,
            'test_loss': float,
            'history': training history,
            'model': trained model
        }

    Örnek:
        >>> result = train_and_evaluate(
        ...     dataset_path='../data/image_dataset',
        ...     use_preprocessing=True,
        ...     epochs=10
        ... )
        >>> print(f"Test Accuracy: {result['test_accuracy']:.4f}")
    """
    print("\n" + "="*70)
    print(f"DENEY BAŞLATILIYOR")
    print("="*70)
    print(f"📁 Dataset: {dataset_path}")
    print(f"🔧 Ön İşleme: {'Evet' if use_preprocessing else 'Hayır'}")
    print(f"📊 Epochs: {epochs}")
    print(f"📦 Batch Size: {batch_size}")
    print(f"🖼️  Image Size: {image_size}")
    print("="*70 + "\n")

    # 1. DATASET YÜKLEME (Keras image_dataset_from_directory)
    print("📂 Dataset yükleniyor...")

    try:
        dataset = keras.preprocessing.image_dataset_from_directory(
            dataset_path,
            image_size=image_size,
            batch_size=batch_size,
            label_mode='binary',  # Real=0, Fake=1
            shuffle=True,
            seed=42
        )
    except Exception as e:
        print(f"❌ Dataset yükleme hatası: {e}")
        print(f"   Lütfen '{dataset_path}' klasörünün 'real/' ve 'fake/' alt klasörleri içerdiğinden emin olun.")
        return None

    # Dataset boyutunu kontrol et
    total_batches = tf.data.experimental.cardinality(dataset).numpy()
    total_samples = total_batches * batch_size
    print(f"✅ Dataset yüklendi: ~{total_samples} görüntü ({total_batches} batch)")

    # 2. ÖN İŞLEME (opsiyonel)
    if use_preprocessing:
        print("🔧 Ön işleme uygulanıyor (Gürültü Giderme)...")

        def preprocess_map(image, label):
            """
            Batch'teki her görüntüye ön işleme uygular
            """
            # TensorFlow function olarak çalıştır
            processed_image = tf.py_function(
                func=preprocess_image,
                inp=[image],
                Tout=tf.float32
            )
            processed_image.set_shape(image.shape)
            return processed_image, label

        def preprocess_image(image):
            """
            Tekil görüntü ön işleme
            """
            # Tensor → numpy
            img_np = image.numpy()

            # uint8'e çevir (0-255)
            if img_np.max() <= 1.0:
                img_np = (img_np * 255).astype(np.uint8)
            else:
                img_np = img_np.astype(np.uint8)

            # Ön işleme: Gürültü giderme
            processed = apply_noise_removal(img_np, kernel_size=5)

            # Float32'ye geri çevir
            processed = processed.astype(np.float32)

            return processed

        dataset = dataset.map(preprocess_map, num_parallel_calls=tf.data.AUTOTUNE)
        print("✅ Ön işleme tamamlandı")

    # 3. NORMALİZASYON (0-255 → 0-1)
    print("🔧 Normalizasyon uygulanıyor (0-1 aralığı)...")
    normalization_layer = keras.layers.Rescaling(1./255)
    dataset = dataset.map(lambda x, y: (normalization_layer(x), y))
    print("✅ Normalizasyon tamamlandı")

    # 4. TRAIN/TEST SPLIT (%80/%20)
    print("🔀 Train/Test split yapılıyor (%80/%20)...")

    train_size = int(0.8 * total_batches)
    test_size = total_batches - train_size

    train_dataset = dataset.take(train_size)
    test_dataset = dataset.skip(train_size)

    # Performance optimization
    train_dataset = train_dataset.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
    test_dataset = test_dataset.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

    print(f"✅ Split tamamlandı:")
    print(f"   - Train: ~{train_size * batch_size} görüntü ({train_size} batch)")
    print(f"   - Test: ~{test_size * batch_size} görüntü ({test_size} batch)")

    # 5. MODEL OLUŞTURMA
    print("\n🔨 CNN modeli oluşturuluyor...")
    model = build_cnn_model(
        input_shape=(*image_size, 3),
        print_summary=(verbose >= 2)
    )
    print("✅ Model oluşturuldu")

    # 6. MODEL EĞİTİMİ
    print(f"\n🚀 Model eğitimi başlıyor ({epochs} epoch)...\n")

    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=3,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1
        )
    ]

    try:
        history = model.fit(
            train_dataset,
            epochs=epochs,
            validation_data=test_dataset,
            callbacks=callbacks,
            verbose=verbose
        )
    except Exception as e:
        print(f"❌ Eğitim hatası: {e}")
        return None

    print("\n✅ Model eğitimi tamamlandı!")

    # 7. TEST DEĞERLENDİRME
    print("\n📊 Test seti değerlendirmesi yapılıyor...")
    test_loss, test_accuracy = model.evaluate(test_dataset, verbose=0)

    print("\n" + "="*70)
    print("SONUÇLAR")
    print("="*70)
    print(f"🎯 Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    print(f"📉 Test Loss: {test_loss:.4f}")
    print("="*70 + "\n")

    # Sonuçları döndür
    return {
        'test_accuracy': test_accuracy,
        'test_loss': test_loss,
        'history': history,
        'model': model
    }


def visualize_training_history(history, save_path='training_history.png'):
    """
    Eğitim geçmişini görselleştirir (accuracy ve loss grafikleri)

    Args:
        history: Keras training history object
        save_path: Görsel kayıt yolu
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy grafiği
    axes[0].plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Accuracy', fontsize=12)
    axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    # Loss grafiği
    axes[1].plot(history.history['loss'], label='Train Loss', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Loss', fontsize=12)
    axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✅ Eğitim grafiği kaydedildi: {save_path}")
    plt.show()


# ==================== TEST KODU ====================
if __name__ == "__main__":
    """
    Bu modülü doğrudan çalıştırarak eğitim fonksiyonunu test edebilirsiniz.
    """
    print("""
    ╔═══════════════════════════════════════════════════════════╗
    ║         EĞİTİM VE DEĞERLENDİRME FONKSİYONU TEST          ║
    ╚═══════════════════════════════════════════════════════════╝
    """)

    # Test dataset yolu
    test_dataset_path = "../data/image_dataset"

    if Path(test_dataset_path).exists():
        print(f"📁 Dataset bulundu: {test_dataset_path}\n")

        # Baseline deney (ön işlemesiz)
        result_baseline = train_and_evaluate(
            dataset_path=test_dataset_path,
            use_preprocessing=False,
            epochs=5,
            batch_size=16,
            verbose=1
        )

        if result_baseline:
            # Eğitim grafiğini kaydet
            visualize_training_history(
                result_baseline['history'],
                save_path='baseline_training.png'
            )

            print("\n" + "="*70)
            print("TEST TAMAMLANDI")
            print("="*70)
            print(f"✅ Baseline Accuracy: {result_baseline['test_accuracy']:.4f}")
            print("="*70)

    else:
        print(f"❌ Dataset bulunamadı: {test_dataset_path}")
        print("   Lütfen önce 'prepare_dataset.py' script'ini çalıştırın.")
