"""
Train the emotion detection CNN on the FER2013 dataset.

Expected folder structure (this is what you get from the Kaggle
"FER2013" dataset in image-folder form):

    data/
        train/
            angry/       *.jpg
            disgust/     *.jpg
            fear/        *.jpg
            happy/       *.jpg
            sad/         *.jpg
            surprise/    *.jpg
            neutral/     *.jpg
        test/
            angry/ ...
            (same structure)

Run:
    python train.py
"""

import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

from model import build_model, IMG_SIZE, EMOTIONS

TRAIN_DIR = "data/train"
TEST_DIR = "data/test"
BATCH_SIZE = 64
EPOCHS = 50
MODEL_OUT = "saved_model/emotion_model.h5"


def get_generators():
    # Augmentation helps a lot since FER2013 is small and noisy
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
    )
    test_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_gen = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        classes=[e.lower() for e in EMOTIONS],
        shuffle=True,
    )
    test_gen = test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        classes=[e.lower() for e in EMOTIONS],
        shuffle=False,
    )
    return train_gen, test_gen


def plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history["accuracy"], label="train")
    axes[0].plot(history.history["val_accuracy"], label="val")
    axes[0].set_title("Accuracy")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="train")
    axes[1].plot(history.history["val_loss"], label="val")
    axes[1].set_title("Loss")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("training_history.png")
    print("Saved training_history.png")


def main():
    train_gen, test_gen = get_generators()
    model = build_model()
    model.summary()

    callbacks = [
        ModelCheckpoint(MODEL_OUT, monitor="val_accuracy", save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
    ]

    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=test_gen,
        callbacks=callbacks,
    )

    plot_history(history)
    print(f"Best model saved to {MODEL_OUT}")


if __name__ == "__main__":
    main()
