"""
CNN Model Mimarisi (İstek 5)
Bu modül, görüntü manipülasyonu tespiti için CNN modelini tanımlar.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models


def build_cnn_model(input_shape=(256, 256, 3), print_summary=True):
    """
    Basit CNN modeli (Binary Classification: Real vs Fake)

    Model Mimarisi:
    - Input: 256x256x3 (RGB görüntü)
    - Conv Block 1: 32 filters
    - Conv Block 2: 64 filters
    - Conv Block 3: 128 filters
    - Dense Block: FC layers
    - Output: 1 neuron (sigmoid) - Binary classification

    Args:
        input_shape: Girdi görüntü boyutu (height, width, channels)
        print_summary: Model özetini yazdır

    Returns:
        Compiled Keras model

    Örnek:
        >>> model = build_cnn_model()
        >>> model.fit(train_data, epochs=10)
    """
    model = keras.Sequential([
        # Input layer
        layers.Input(shape=input_shape, name='input_layer'),

        # Convolutional Block 1
        layers.Conv2D(32, (3, 3), activation='relu', padding='same', name='conv1_1'),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same', name='conv1_2'),
        layers.MaxPooling2D((2, 2), name='pool1'),
        layers.Dropout(0.25, name='dropout1'),

        # Convolutional Block 2
        layers.Conv2D(64, (3, 3), activation='relu', padding='same', name='conv2_1'),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same', name='conv2_2'),
        layers.MaxPooling2D((2, 2), name='pool2'),
        layers.Dropout(0.25, name='dropout2'),

        # Convolutional Block 3
        layers.Conv2D(128, (3, 3), activation='relu', padding='same', name='conv3_1'),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same', name='conv3_2'),
        layers.MaxPooling2D((2, 2), name='pool3'),
        layers.Dropout(0.25, name='dropout3'),

        # Flatten
        layers.Flatten(name='flatten'),

        # Dense Block
        layers.Dense(256, activation='relu', name='dense1'),
        layers.Dropout(0.5, name='dropout4'),
        layers.Dense(128, activation='relu', name='dense2'),
        layers.Dropout(0.5, name='dropout5'),

        # Output layer (Binary classification)
        layers.Dense(1, activation='sigmoid', name='output')
    ], name='Manipulation_Detection_CNN')

    # Model compile (İstek 5: Accuracy metriği)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    # Model özetini yazdır
    if print_summary:
        print("\n" + "="*60)
        print("CNN MODEL MİMARİSİ")
        print("="*60)
        model.summary()
        print("="*60 + "\n")

    return model


def build_simple_cnn_model(input_shape=(256, 256, 3)):
    """
    Daha basit ve hızlı CNN modeli (küçük dataset'ler için)

    Args:
        input_shape: Girdi görüntü boyutu

    Returns:
        Compiled Keras model
    """
    model = keras.Sequential([
        layers.Input(shape=input_shape),

        # Conv Block 1
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        # Conv Block 2
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        # Conv Block 3
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        # Dense
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid')
    ], name='Simple_CNN')

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model


def build_augmented_cnn_model(input_shape=(256, 256, 3), data_augmentation=True):
    """
    Data augmentation katmanı eklenmiş CNN modeli

    Data augmentation, küçük dataset'lerde overfitting'i önler.

    Args:
        input_shape: Girdi görüntü boyutu
        data_augmentation: Data augmentation katmanı eklensin mi?

    Returns:
        Compiled Keras model
    """
    model_layers = []

    # Input
    model_layers.append(layers.Input(shape=input_shape))

    # Data Augmentation (eğitim sırasında random transformations)
    if data_augmentation:
        model_layers.extend([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
            layers.RandomContrast(0.1)
        ])

    # CNN Layers
    model_layers.extend([
        # Block 1
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 2
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 3
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Dense
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid')
    ])

    model = keras.Sequential(model_layers, name='Augmented_CNN')

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model


def visualize_model_architecture(model, save_path='model_architecture.png'):
    """
    Model mimarisini görselleştirir

    Args:
        model: Keras model
        save_path: Görsel kayıt yolu
    """
    try:
        keras.utils.plot_model(
            model,
            to_file=save_path,
            show_shapes=True,
            show_layer_names=True,
            rankdir='TB',  # Top to Bottom
            expand_nested=True,
            dpi=150
        )
        print(f"✅ Model mimarisi kaydedildi: {save_path}")
    except Exception as e:
        print(f"⚠️  Model görselleştirme hatası: {e}")
        print("   (graphviz kurulu olmayabilir)")


# ==================== TEST KODU ====================
if __name__ == "__main__":
    """
    Bu modülü doğrudan çalıştırarak model mimarisini test edebilirsiniz.
    """
    print("""
    ╔═══════════════════════════════════════════════════════════╗
    ║              CNN MODEL MİMARİSİ TEST                     ║
    ╚═══════════════════════════════════════════════════════════╝
    """)

    # Model oluştur
    print("🔨 Model oluşturuluyor...\n")
    model = build_cnn_model(input_shape=(256, 256, 3), print_summary=True)

    # Model bilgileri
    print("\n📊 MODEL BİLGİLERİ:")
    print(f"   - Toplam parametre sayısı: {model.count_params():,}")
    print(f"   - Katman sayısı: {len(model.layers)}")
    print(f"   - Input shape: {model.input_shape}")
    print(f"   - Output shape: {model.output_shape}")

    # Test prediction (dummy data)
    print("\n🧪 Test prediction...")
    import numpy as np
    dummy_input = np.random.rand(1, 256, 256, 3).astype(np.float32)
    prediction = model.predict(dummy_input, verbose=0)
    print(f"   - Input shape: {dummy_input.shape}")
    print(f"   - Prediction: {prediction[0][0]:.4f}")
    print(f"   - Sınıf: {'FAKE' if prediction[0][0] > 0.5 else 'REAL'}")

    # Model mimarisini kaydet
    print("\n💾 Model mimarisi kaydediliyor...")
    visualize_model_architecture(model, save_path='cnn_architecture.png')

    print("\n✅ Model testi tamamlandı!")
