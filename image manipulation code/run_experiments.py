"""
Deneyleri Çalıştırma ve Sonuç Alma (İstek 7)
Bu script, tüm deneyleri çalıştırır ve bulgular tablosunu oluşturur.
"""

import pandas as pd
import time
from datetime import datetime
from pathlib import Path
import json

# Kendi modüllerimiz
from train_and_evaluate import train_and_evaluate, visualize_training_history


# ==================== AYARLAR ====================
EPOCHS = 15  # Her deney için epoch sayısı
BATCH_SIZE = 32  # Batch boyutu
IMAGE_SIZE = (256, 256)  # Görüntü boyutu
# ================================================


def run_all_experiments(save_results=True):
    """
    Tüm deneyleri (4 adet) çalıştırır ve sonuçları raporlar (İstek 7)

    Deneyler:
    1. Video Dataset (Baseline)
    2. Video Dataset (Ön İşlemeli)
    3. Image Dataset (Baseline)
    4. Image Dataset (Ön İşlemeli)

    Args:
        save_results: Sonuçları CSV ve JSON olarak kaydet

    Returns:
        DataFrame: Tüm deney sonuçları
    """
    print("""
    ╔═══════════════════════════════════════════════════════════╗
    ║        DENEYLER BAŞLATILIYOR (4 DENEY)                   ║
    ║        Görüntü Adli Bilişimi - Vize Projesi              ║
    ╚═══════════════════════════════════════════════════════════╝
    """)

    results = []
    experiment_start_time = time.time()

    # ==================== DENEY 1 ====================
    print("\n" + "█"*70)
    print("█" + " "*68 + "█")
    print("█" + "  DENEY 1: Video Dataset (Baseline)".center(68) + "█")
    print("█" + " "*68 + "█")
    print("█"*70)

    exp1_start = time.time()
    result1 = train_and_evaluate(
        dataset_path='../data/video_dataset',
        use_preprocessing=False,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        verbose=1
    )
    exp1_time = time.time() - exp1_start

    if result1:
        results.append({
            'Deney': 'Deney 1',
            'Dataset': 'Video',
            'Preprocessing': 'Hayır',
            'Accuracy': f'{result1["test_accuracy"]:.4f}',
            'Loss': f'{result1["test_loss"]:.4f}',
            'Training Time (s)': f'{exp1_time:.1f}'
        })

        # Eğitim grafiğini kaydet
        visualize_training_history(
            result1['history'],
            save_path='deney1_video_baseline_history.png'
        )
    else:
        print("❌ Deney 1 başarısız!")

    # ==================== DENEY 2 ====================
    print("\n" + "█"*70)
    print("█" + " "*68 + "█")
    print("█" + "  DENEY 2: Video Dataset (Ön İşlemeli)".center(68) + "█")
    print("█" + " "*68 + "█")
    print("█"*70)

    exp2_start = time.time()
    result2 = train_and_evaluate(
        dataset_path='../data/video_dataset',
        use_preprocessing=True,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        verbose=1
    )
    exp2_time = time.time() - exp2_start

    if result2:
        results.append({
            'Deney': 'Deney 2',
            'Dataset': 'Video',
            'Preprocessing': 'Evet',
            'Accuracy': f'{result2["test_accuracy"]:.4f}',
            'Loss': f'{result2["test_loss"]:.4f}',
            'Training Time (s)': f'{exp2_time:.1f}'
        })

        visualize_training_history(
            result2['history'],
            save_path='deney2_video_preprocessed_history.png'
        )
    else:
        print("❌ Deney 2 başarısız!")

    # ==================== DENEY 3 ====================
    print("\n" + "█"*70)
    print("█" + " "*68 + "█")
    print("█" + "  DENEY 3: Image Dataset (Baseline)".center(68) + "█")
    print("█" + " "*68 + "█")
    print("█"*70)

    exp3_start = time.time()
    result3 = train_and_evaluate(
        dataset_path='../data/image_dataset',
        use_preprocessing=False,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        verbose=1
    )
    exp3_time = time.time() - exp3_start

    if result3:
        results.append({
            'Deney': 'Deney 3',
            'Dataset': 'Image',
            'Preprocessing': 'Hayır',
            'Accuracy': f'{result3["test_accuracy"]:.4f}',
            'Loss': f'{result3["test_loss"]:.4f}',
            'Training Time (s)': f'{exp3_time:.1f}'
        })

        visualize_training_history(
            result3['history'],
            save_path='deney3_image_baseline_history.png'
        )
    else:
        print("❌ Deney 3 başarısız!")

    # ==================== DENEY 4 ====================
    print("\n" + "█"*70)
    print("█" + " "*68 + "█")
    print("█" + "  DENEY 4: Image Dataset (Ön İşlemeli)".center(68) + "█")
    print("█" + " "*68 + "█")
    print("█"*70)

    exp4_start = time.time()
    result4 = train_and_evaluate(
        dataset_path='../data/image_dataset',
        use_preprocessing=True,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        verbose=1
    )
    exp4_time = time.time() - exp4_start

    if result4:
        results.append({
            'Deney': 'Deney 4',
            'Dataset': 'Image',
            'Preprocessing': 'Evet',
            'Accuracy': f'{result4["test_accuracy"]:.4f}',
            'Loss': f'{result4["test_loss"]:.4f}',
            'Training Time (s)': f'{exp4_time:.1f}'
        })

        visualize_training_history(
            result4['history'],
            save_path='deney4_image_preprocessed_history.png'
        )
    else:
        print("❌ Deney 4 başarısız!")

    # ==================== SONUÇLARI GÖSTER ====================
    total_time = time.time() - experiment_start_time

    print("\n\n" + "="*70)
    print("="*70)
    print("  BULGULAR TABLOSU (TÜM DENEYLER)".center(70))
    print("="*70)
    print("="*70 + "\n")

    # DataFrame oluştur
    df = pd.DataFrame(results)
    print(df.to_string(index=False))

    print("\n" + "="*70)
    print(f"⏱️  Toplam Süre: {total_time/60:.1f} dakika ({total_time:.1f} saniye)")
    print(f"📅 Tarih: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70 + "\n")

    # ==================== SONUÇLARI KAYDET ====================
    if save_results:
        # CSV olarak kaydet
        csv_filename = 'experiment_results.csv'
        df.to_csv(csv_filename, index=False)
        print(f"✅ Sonuçlar CSV olarak kaydedildi: {csv_filename}")

        # JSON olarak kaydet (detaylı)
        json_data = {
            'experiment_date': datetime.now().isoformat(),
            'total_time_seconds': total_time,
            'settings': {
                'epochs': EPOCHS,
                'batch_size': BATCH_SIZE,
                'image_size': IMAGE_SIZE
            },
            'results': results
        }

        json_filename = 'experiment_results.json'
        with open(json_filename, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)
        print(f"✅ Sonuçlar JSON olarak kaydedildi: {json_filename}")

    return df


def compare_preprocessing_impact(results_df):
    """
    Ön işlemenin etkisini karşılaştırır

    Args:
        results_df: Deney sonuçları DataFrame
    """
    print("\n" + "="*70)
    print("ÖN İŞLEME ETKİSİ ANALİZİ")
    print("="*70)

    for dataset in ['Video', 'Image']:
        baseline = results_df[
            (results_df['Dataset'] == dataset) &
            (results_df['Preprocessing'] == 'Hayır')
        ]
        preprocessed = results_df[
            (results_df['Dataset'] == dataset) &
            (results_df['Preprocessing'] == 'Evet')
        ]

        if not baseline.empty and not preprocessed.empty:
            baseline_acc = float(baseline['Accuracy'].values[0])
            preprocessed_acc = float(preprocessed['Accuracy'].values[0])
            improvement = preprocessed_acc - baseline_acc
            improvement_pct = (improvement / baseline_acc) * 100

            print(f"\n📊 {dataset} Dataset:")
            print(f"   - Baseline: {baseline_acc:.4f}")
            print(f"   - Preprocessed: {preprocessed_acc:.4f}")
            print(f"   - İyileşme: {improvement:+.4f} ({improvement_pct:+.2f}%)")

    print("="*70 + "\n")


def check_datasets_exist():
    """
    Gerekli dataset'lerin var olup olmadığını kontrol eder
    """
    video_dataset = Path('../data/video_dataset')
    image_dataset = Path('../data/image_dataset')

    print("📁 Dataset Kontrolü:")

    datasets_ok = True

    # Video dataset
    if video_dataset.exists():
        video_real = list((video_dataset / 'real').glob('*.*'))
        video_fake = list((video_dataset / 'fake').glob('*.*'))
        print(f"   ✅ Video Dataset: {len(video_real)} real, {len(video_fake)} fake")
    else:
        print(f"   ❌ Video Dataset bulunamadı: {video_dataset}")
        datasets_ok = False

    # Image dataset
    if image_dataset.exists():
        image_real = list((image_dataset / 'real').glob('*.*'))
        image_fake = list((image_dataset / 'fake').glob('*.*'))
        print(f"   ✅ Image Dataset: {len(image_real)} real, {len(image_fake)} fake")
    else:
        print(f"   ❌ Image Dataset bulunamadı: {image_dataset}")
        datasets_ok = False

    print()

    if not datasets_ok:
        print("⚠️  UYARI: Bazı dataset'ler eksik!")
        print("   Lütfen önce şu scriptleri çalıştırın:")
        print("   1. cd '../deepfake code' && python extract_frames.py")
        print("   2. python prepare_dataset.py")
        print()
        return False

    return True


# ==================== ANA PROGRAM ====================
if __name__ == "__main__":
    # Dataset kontrolü
    if not check_datasets_exist():
        print("❌ Dataset'ler hazır değil. Çıkılıyor...")
        exit(1)

    # Deneyleri çalıştır
    print("🚀 Deneyler başlatılıyor...\n")

    results_df = run_all_experiments(save_results=True)

    # Ön işleme etkisini analiz et
    if not results_df.empty:
        compare_preprocessing_impact(results_df)

        print("\n" + "="*70)
        print("✅ TÜM DENEYLER TAMAMLANDI!")
        print("="*70)
        print("\n💡 Sonraki Adımlar:")
        print("   - experiment_results.csv dosyasını raporunuza ekleyin")
        print("   - deney*_history.png grafiklerini inceleyin")
        print("   - Sonuçları yorumlayın ve bulgular bölümünü yazın")
        print("="*70 + "\n")
    else:
        print("❌ Hiçbir deney tamamlanamadı!")
