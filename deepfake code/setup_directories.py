"""
Klasör Yapısı Oluşturma Utility
Bu script, frame extraction için gerekli klasör yapısını oluşturur.
"""

import os
from pathlib import Path


def setup_directories(base_dir=None):
    """
    Proje için gerekli klasör yapısını oluşturur

    Args:
        base_dir: Ana proje dizini (varsayılan: script'in bulunduğu dizin)
    """
    if base_dir is None:
        base_dir = Path(__file__).parent.parent  # deepfake code'un bir üst klasörü

    base_path = Path(base_dir)

    # Oluşturulacak klasörler
    directories = [
        base_path / "data",
        base_path / "data" / "video_dataset",
        base_path / "data" / "video_dataset" / "real",
        base_path / "data" / "video_dataset" / "fake",
        base_path / "deepfake dataset",  # Video klasörü (eğer yoksa)
    ]

    print("=" * 60)
    print("KLASÖR YAPISI OLUŞTURULUYOR")
    print("=" * 60)

    created = []
    existed = []

    for directory in directories:
        if not directory.exists():
            directory.mkdir(parents=True, exist_ok=True)
            created.append(directory)
            print(f"✅ Oluşturuldu: {directory}")
        else:
            existed.append(directory)
            print(f"ℹ️  Zaten var: {directory}")

    print("\n" + "=" * 60)
    print("ÖZET")
    print("=" * 60)
    print(f"📁 Yeni oluşturulan: {len(created)}")
    print(f"📂 Mevcut olan: {len(existed)}")
    print("=" * 60)

    # Klasör yapısını görselleştir
    print("\n📂 PROJE YAPISI:")
    print("""
    Vize Proje/
    ├── deepfake dataset/          # 👈 Kaynak videoları buraya koy
    │   ├── 1.mp4
    │   ├── 2.mp4
    │   ├── 3.mp4
    │   ├── 4.mp4
    │   └── 5.mov
    ├── deepfake code/             # 👈 Kodlar burada
    │   ├── extract_frames.py
    │   ├── deepfake_extraction_colab.ipynb
    │   └── setup_directories.py
    └── data/                      # 👈 Çıktılar buraya kaydedilecek
        └── video_dataset/
            ├── real/              # Gerçek video frameleri
            └── fake/              # Deepfake video frameleri
    """)

    return base_path


def check_videos(video_dir):
    """
    Video klasörünü kontrol eder

    Args:
        video_dir: Video klasörü yolu
    """
    video_path = Path(video_dir)

    if not video_path.exists():
        print(f"\n⚠️  UYARI: Video klasörü bulunamadı: {video_path}")
        print("   Lütfen 'deepfake dataset' klasörünü oluşturun ve videoları ekleyin!")
        return False

    # Video dosyalarını bul
    video_extensions = ['.mp4', '.mov', '.avi', '.mkv']
    videos = []
    for ext in video_extensions:
        videos.extend(list(video_path.glob(f'*{ext}')))

    print(f"\n📹 VIDEO DOSYALARI ({len(videos)} adet):")
    if videos:
        for video in sorted(videos):
            size_mb = video.stat().st_size / (1024 * 1024)
            print(f"   ✅ {video.name} ({size_mb:.2f} MB)")
    else:
        print("   ❌ Hiç video bulunamadı!")
        print("   Lütfen videoları 'deepfake dataset' klasörüne ekleyin!")
        return False

    return True


if __name__ == "__main__":
    print("""
    ╔═══════════════════════════════════════════════════════════╗
    ║        DEEPFAKE PROJECT - DIRECTORY SETUP                ║
    ║        Klasör Yapısı Oluşturma Aracı                     ║
    ╚═══════════════════════════════════════════════════════════╝
    """)

    # Klasörleri oluştur
    base_dir = setup_directories()

    # Video klasörünü kontrol et
    video_dir = base_dir / "deepfake dataset"
    videos_ok = check_videos(video_dir)

    print("\n" + "=" * 60)
    if videos_ok:
        print("✅ HAZIR! extract_frames.py script'ini çalıştırabilirsiniz.")
    else:
        print("⚠️  Videoları ekledikten sonra extract_frames.py'yi çalıştırın.")
    print("=" * 60)
