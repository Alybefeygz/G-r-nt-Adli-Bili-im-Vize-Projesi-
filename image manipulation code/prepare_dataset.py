"""
Görüntü Manipülasyonu Dataset Hazırlama (İstek 3)
Bu script, görüntüleri Real/Fake olarak ayırıp klasörlere kopyalar.
"""

import shutil
from pathlib import Path
import os


# ==================== YAPIYI ÖZELLEŞTİRME ====================
# Hangi görüntünün real/fake olduğunu burada belirleyin
IMAGE_LABELS = {
    '1.jpeg': 'fake',
    '2.jpeg': 'real',
    '3.jpeg': 'fake',
    '4.jpeg': 'real',
    '5.jpeg': 'fake',
    '6.jpeg': 'real',
    '7.jpeg': 'fake',
    '8.jpg': 'real',
    '9.jpeg': 'fake',
    '10.jpeg': 'real',
    '11.png': 'fake',
    '12.jpeg': 'real',
    '13.jpeg': 'fake',
    '14.jpeg': 'real',
    '15.jpeg': 'fake',
    '16.jpeg': 'real',
    '17.jpeg': 'fake',
    '18.jpg': 'real',
    '20.jpg': 'fake',
    '21.jpg': 'real',
    '22.jpg': 'fake',
    '23.jpg': 'real',
    '24.jpg': 'fake',
    '25.jpg': 'real',
    '26.jpg': 'fake',
    '27.jpg': 'real',
    '28.png': 'fake',
    '29.png': 'real',
    '30.png': 'fake'
}
# ============================================================


def create_directory_structure(output_base):
    """
    Gerekli klasör yapısını oluşturur

    Args:
        output_base: Ana çıktı klasörü (data/image_dataset)

    Returns:
        Tuple: (real_dir, fake_dir) klasör yolları
    """
    base_path = Path(output_base)
    real_dir = base_path / 'real'
    fake_dir = base_path / 'fake'

    # Klasörleri oluştur
    real_dir.mkdir(parents=True, exist_ok=True)
    fake_dir.mkdir(parents=True, exist_ok=True)

    print(f"✅ Klasör yapısı oluşturuldu:")
    print(f"   - Real: {real_dir}")
    print(f"   - Fake: {fake_dir}")

    return str(real_dir), str(fake_dir)


def prepare_image_dataset(source_folder, output_base, image_labels):
    """
    Görüntüleri real/fake klasörlerine kopyalar (shutil kullanarak)

    Args:
        source_folder: Kaynak görüntü klasörü
        output_base: Çıktı klasörü (data/image_dataset)
        image_labels: Görüntü-label mapping dictionary

    Returns:
        dict: İstatistikler
    """
    # Klasör yapısını oluştur
    real_dir, fake_dir = create_directory_structure(output_base)

    print("\n" + "="*60)
    print("GÖRÜNTÜ DATASET HAZIRLAMA BAŞLADI")
    print("="*60 + "\n")

    stats = {
        'total_images': 0,
        'real_images': 0,
        'fake_images': 0,
        'errors': []
    }

    source_path = Path(source_folder)

    # Her görüntü için
    for image_file, label in image_labels.items():
        image_path = source_path / image_file

        if not image_path.exists():
            error_msg = f"Görüntü bulunamadı: {image_file}"
            print(f"❌ {error_msg}")
            stats['errors'].append(error_msg)
            continue

        # Label'a göre çıktı klasörünü belirle
        output_dir = real_dir if label == 'real' else fake_dir

        # Hedef yol
        dest_path = Path(output_dir) / image_file

        # Görüntüyü kopyala (shutil.copy2 - metadata ile birlikte)
        try:
            shutil.copy2(str(image_path), str(dest_path))

            # İstatistikleri güncelle
            stats['total_images'] += 1
            if label == 'real':
                stats['real_images'] += 1
                print(f"✅ {image_file} → REAL klasörüne kopyalandı")
            else:
                stats['fake_images'] += 1
                print(f"✅ {image_file} → FAKE klasörüne kopyalandı")

        except Exception as e:
            error_msg = f"Kopyalama hatası ({image_file}): {e}"
            print(f"❌ {error_msg}")
            stats['errors'].append(error_msg)

    return stats


def verify_dataset(output_base):
    """
    Oluşturulan dataset'i doğrular

    Args:
        output_base: Dataset klasörü
    """
    base_path = Path(output_base)
    real_dir = base_path / 'real'
    fake_dir = base_path / 'fake'

    # Real görüntüleri say
    real_images = list(real_dir.glob('*.*'))
    real_count = len([f for f in real_images if f.suffix.lower() in ['.jpg', '.jpeg', '.png']])

    # Fake görüntüleri say
    fake_images = list(fake_dir.glob('*.*'))
    fake_count = len([f for f in fake_images if f.suffix.lower() in ['.jpg', '.jpeg', '.png']])

    print("\n" + "="*60)
    print("DATASET DOĞRULAMA")
    print("="*60)
    print(f"📁 Real klasörü: {real_count} görüntü")
    print(f"📁 Fake klasörü: {fake_count} görüntü")
    print(f"📊 Toplam: {real_count + fake_count} görüntü")
    print("="*60)

    # Örnekleri göster
    if real_count > 0:
        print("\n📸 Real Örnekler (ilk 5):")
        for img in sorted(real_images)[:5]:
            if img.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                size_kb = img.stat().st_size / 1024
                print(f"   - {img.name} ({size_kb:.1f} KB)")

    if fake_count > 0:
        print("\n📸 Fake Örnekler (ilk 5):")
        for img in sorted(fake_images)[:5]:
            if img.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                size_kb = img.stat().st_size / 1024
                print(f"   - {img.name} ({size_kb:.1f} KB)")


def print_statistics(stats):
    """İstatistikleri ekrana yazdır"""
    print("\n" + "="*60)
    print("İŞLEM TAMAMLANDI - İSTATİSTİKLER")
    print("="*60)
    print(f"📊 Toplam Görüntü: {stats['total_images']}")
    print(f"   ├─ Real: {stats['real_images']}")
    print(f"   └─ Fake: {stats['fake_images']}")

    if stats['errors']:
        print(f"\n⚠️  Hatalar ({len(stats['errors'])}):")
        for error in stats['errors']:
            print(f"   - {error}")
    print("="*60 + "\n")


# ==================== ANA PROGRAM ====================
if __name__ == "__main__":
    # Yolları tanımla
    SOURCE_FOLDER = "../Image Manipulation Dataset"  # Kaynak görüntüler
    OUTPUT_BASE = "../data/image_dataset"  # Çıktı klasörü

    print("""
    ╔═══════════════════════════════════════════════════════════╗
    ║     IMAGE MANIPULATION DATASET PREPARATION TOOL          ║
    ║     Görüntü Adli Bilişimi - Vize Projesi                ║
    ╚═══════════════════════════════════════════════════════════╝
    """)

    # Dataset'i hazırla
    stats = prepare_image_dataset(SOURCE_FOLDER, OUTPUT_BASE, IMAGE_LABELS)

    # İstatistikleri göster
    print_statistics(stats)

    # Dataset'i doğrula
    verify_dataset(OUTPUT_BASE)

    print("✅ Dataset hazırlama tamamlandı!")
    print(f"\n💡 Sonraki adım: Model eğitimi için 'train_and_evaluate.py' kullanın")
