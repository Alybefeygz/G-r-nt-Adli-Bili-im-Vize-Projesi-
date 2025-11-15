"""
Deepfake Video Frame Extraction Script
Bu script, deepfake ve gerçek videoları çerçevelere (frame) ayırır.
"""

import cv2
import numpy as np
import os
from pathlib import Path
import matplotlib.pyplot as plt


# ==================== YAPILI ÖZELLEŞTİRME ====================
# Hangi videonun real/fake olduğunu burada belirleyin
VIDEO_LABELS = {
    '1.mp4': 'fake',
    '2.mp4': 'real',
    '3.mp4': 'fake',
    '4.mp4': 'real',
    '5.mov': 'fake'
}

# Ayarlar
NUM_FRAMES_PER_VIDEO = 10  # Her videodan çıkarılacak frame sayısı
FRAME_FORMAT = 'jpg'  # Çıktı formatı (jpg, png)
# ============================================================


def create_directory_structure(base_output_dir):
    """
    Gerekli klasör yapısını oluşturur

    Args:
        base_output_dir: Ana çıktı klasörü (data/video_dataset)

    Returns:
        Tuple: (real_dir, fake_dir) klasör yolları
    """
    base_path = Path(base_output_dir)
    real_dir = base_path / 'real'
    fake_dir = base_path / 'fake'

    # Klasörleri oluştur
    real_dir.mkdir(parents=True, exist_ok=True)
    fake_dir.mkdir(parents=True, exist_ok=True)

    print(f"✅ Klasör yapısı oluşturuldu:")
    print(f"   - Real: {real_dir}")
    print(f"   - Fake: {fake_dir}")

    return str(real_dir), str(fake_dir)


def extract_frames(video_path, output_dir, num_frames=10, video_name=None):
    """
    Bir videodan eşit aralıklarla N frame çıkarır

    Args:
        video_path: Video dosya yolu
        output_dir: Çıktı klasörü (real veya fake)
        num_frames: Çıkarılacak frame sayısı
        video_name: Video ismi (dosya adından otomatik alınır)

    Returns:
        int: Çıkarılan frame sayısı
    """
    # Video adını al
    if video_name is None:
        video_name = Path(video_path).stem  # Uzantısız dosya adı

    # Video'yu aç
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"❌ HATA: Video açılamadı - {video_path}")
        return 0

    # Toplam frame sayısını al
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames == 0:
        print(f"❌ HATA: Video boş - {video_path}")
        cap.release()
        return 0

    # Frame indekslerini hesapla (eşit aralıklarla)
    if total_frames < num_frames:
        # Video çok kısa, tüm frameleri al
        frame_indices = list(range(total_frames))
        print(f"⚠️  UYARI: Video {total_frames} frame içeriyor, {num_frames} yerine hepsi alınacak")
    else:
        # Eşit aralıklarla frame seç
        frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)

    # Frame'leri çıkar
    extracted_count = 0
    for idx, frame_idx in enumerate(frame_indices):
        # Frame pozisyonunu ayarla
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

        # Frame'i oku
        ret, frame = cap.read()

        if ret:
            # Dosya adı oluştur: {video_name}_frame_{idx}.jpg
            output_filename = f"{video_name}_frame_{idx:03d}.{FRAME_FORMAT}"
            output_path = os.path.join(output_dir, output_filename)

            # Frame'i kaydet
            cv2.imwrite(output_path, frame)
            extracted_count += 1
        else:
            print(f"⚠️  Frame {frame_idx} okunamadı")

    cap.release()
    return extracted_count


def process_dataset(source_folder, output_base, video_labels):
    """
    Tüm videoları işle ve frameleri kategorize et

    Args:
        source_folder: Kaynak video klasörü
        output_base: Çıktı klasörü (data/video_dataset)
        video_labels: Video-label mapping dictionary

    Returns:
        dict: İstatistikler
    """
    # Klasör yapısını oluştur
    real_dir, fake_dir = create_directory_structure(output_base)

    print("\n" + "="*60)
    print("FRAME EXTRACTION BAŞLADI")
    print("="*60 + "\n")

    stats = {
        'total_videos': 0,
        'total_frames': 0,
        'real_frames': 0,
        'fake_frames': 0,
        'errors': []
    }

    source_path = Path(source_folder)

    # Her video için
    for video_file, label in video_labels.items():
        video_path = source_path / video_file

        if not video_path.exists():
            error_msg = f"Video bulunamadı: {video_file}"
            print(f"❌ {error_msg}")
            stats['errors'].append(error_msg)
            continue

        # Label'a göre çıktı klasörünü belirle
        output_dir = real_dir if label == 'real' else fake_dir

        print(f"📹 İşleniyor: {video_file} ({label.upper()})")

        # Frame'leri çıkar
        extracted = extract_frames(
            str(video_path),
            output_dir,
            NUM_FRAMES_PER_VIDEO,
            Path(video_file).stem
        )

        # İstatistikleri güncelle
        stats['total_videos'] += 1
        stats['total_frames'] += extracted

        if label == 'real':
            stats['real_frames'] += extracted
        else:
            stats['fake_frames'] += extracted

        print(f"   ✅ {extracted} frame çıkarıldı\n")

    return stats


def visualize_samples(real_dir, fake_dir, num_samples=5):
    """
    Real ve fake framelerin örnek görüntülerini göster

    Args:
        real_dir: Real frameler klasörü
        fake_dir: Fake frameler klasörü
        num_samples: Gösterilecek örnek sayısı
    """
    # Real ve fake frameleri al
    real_frames = sorted(Path(real_dir).glob(f'*.{FRAME_FORMAT}'))[:num_samples]
    fake_frames = sorted(Path(fake_dir).glob(f'*.{FRAME_FORMAT}'))[:num_samples]

    # Matplotlib figure oluştur
    fig, axes = plt.subplots(2, num_samples, figsize=(15, 6))
    fig.suptitle('Frame Örnekleri: Real vs Fake', fontsize=16, fontweight='bold')

    # Real frameleri göster
    for i, frame_path in enumerate(real_frames):
        img = cv2.imread(str(frame_path))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # BGR -> RGB
        axes[0, i].imshow(img_rgb)
        axes[0, i].axis('off')
        axes[0, i].set_title(f'Real #{i+1}', fontsize=10)

    # Fake frameleri göster
    for i, frame_path in enumerate(fake_frames):
        img = cv2.imread(str(frame_path))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        axes[1, i].imshow(img_rgb)
        axes[1, i].axis('off')
        axes[1, i].set_title(f'Fake #{i+1}', fontsize=10)

    # Boş subplot'ları doldur (örnek sayısı yetersizse)
    for i in range(len(real_frames), num_samples):
        axes[0, i].axis('off')
    for i in range(len(fake_frames), num_samples):
        axes[1, i].axis('off')

    plt.tight_layout()
    plt.savefig('frame_samples.png', dpi=150, bbox_inches='tight')
    print("\n✅ Görselleştirme kaydedildi: frame_samples.png")
    plt.show()


def print_statistics(stats):
    """İstatistikleri ekrana yazdır"""
    print("\n" + "="*60)
    print("İŞLEM TAMAMLANDI - İSTATİSTİKLER")
    print("="*60)
    print(f"📊 Toplam Video: {stats['total_videos']}")
    print(f"🎞️  Toplam Frame: {stats['total_frames']}")
    print(f"   ├─ Real: {stats['real_frames']}")
    print(f"   └─ Fake: {stats['fake_frames']}")

    if stats['errors']:
        print(f"\n⚠️  Hatalar ({len(stats['errors'])}):")
        for error in stats['errors']:
            print(f"   - {error}")
    print("="*60 + "\n")


# ==================== ANA PROGRAM ====================
if __name__ == "__main__":
    # Yolları tanımla
    SOURCE_FOLDER = "../deepfake dataset"  # Video klasörü
    OUTPUT_BASE = "../data/video_dataset"  # Çıktı klasörü

    print("""
    ╔═══════════════════════════════════════════════════════════╗
    ║       DEEPFAKE VIDEO FRAME EXTRACTION TOOL               ║
    ║       Görüntü Adli Bilişimi - Vize Projesi              ║
    ╚═══════════════════════════════════════════════════════════╝
    """)

    # Dataset'i işle
    stats = process_dataset(SOURCE_FOLDER, OUTPUT_BASE, VIDEO_LABELS)

    # İstatistikleri göster
    print_statistics(stats)

    # Görselleştirme (isteğe bağlı)
    try:
        real_dir = Path(OUTPUT_BASE) / 'real'
        fake_dir = Path(OUTPUT_BASE) / 'fake'
        visualize_samples(str(real_dir), str(fake_dir), num_samples=5)
    except Exception as e:
        print(f"⚠️  Görselleştirme hatası: {e}")

    print("✅ Tüm işlemler tamamlandı!")
