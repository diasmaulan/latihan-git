"""Modul pemuatan dataset citra daun untuk eksperimen klasifikasi penyakit tanaman.

Modul ini memusatkan seluruh proses pembacaan dataset agar kode pelatihan dan
inferensi tetap terstruktur, konsisten, serta mudah direplikasi untuk kebutuhan
penelitian akademik.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

from tensorflow.keras.preprocessing.image import ImageDataGenerator


# Ukuran input standar ResNet50 pretrained ImageNet.
IMAGE_SIZE: Tuple[int, int] = (224, 224)

# Direktori dataset mengikuti struktur train/validation/test.
TRAIN_DIR_NAME = "train"
VALIDATION_DIR_NAME = "validation"
TEST_DIR_NAME = "test"


class DatasetDirectoryError(FileNotFoundError):
    """Exception khusus ketika struktur direktori dataset tidak lengkap."""


def validate_dataset_directories(dataset_dir: str | Path) -> tuple[Path, Path, Path]:
    """Memvalidasi keberadaan folder train, validation, dan test.

    Args:
        dataset_dir: Path utama dataset yang memiliki subfolder train,
            validation, dan test.

    Returns:
        Tuple berisi path train, validation, dan test.

    Raises:
        DatasetDirectoryError: Jika salah satu direktori wajib tidak ditemukan.
    """

    dataset_path = Path(dataset_dir)
    train_dir = dataset_path / TRAIN_DIR_NAME
    validation_dir = dataset_path / VALIDATION_DIR_NAME
    test_dir = dataset_path / TEST_DIR_NAME

    missing_directories = [
        str(directory)
        for directory in (train_dir, validation_dir, test_dir)
        if not directory.is_dir()
    ]

    if missing_directories:
        raise DatasetDirectoryError(
            "Struktur dataset tidak lengkap. Direktori berikut tidak ditemukan: "
            + ", ".join(missing_directories)
        )

    return train_dir, validation_dir, test_dir


def build_image_data_generators() -> tuple[ImageDataGenerator, ImageDataGenerator]:
    """Membuat ImageDataGenerator untuk data latih dan evaluasi.

    Data latih diberikan augmentasi ringan agar model lebih robust, sedangkan
    data validasi dan test hanya dinormalisasi supaya evaluasi tetap objektif.
    """

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True,
    )

    evaluation_datagen = ImageDataGenerator(rescale=1.0 / 255)

    return train_datagen, evaluation_datagen


def create_data_generators(
    dataset_dir: str | Path = "dataset",
    batch_size: int = 32,
    image_size: tuple[int, int] = IMAGE_SIZE,
):
    """Membuat generator train, validation, dan test dari direktori dataset.

    Args:
        dataset_dir: Direktori utama dataset.
        batch_size: Ukuran batch yang digunakan generator.
        image_size: Ukuran gambar setelah resize.

    Returns:
        Tuple generator train, validation, dan test.
    """

    train_dir, validation_dir, test_dir = validate_dataset_directories(dataset_dir)
    train_datagen, evaluation_datagen = build_image_data_generators()

    # Generator latih menggunakan shuffle untuk meningkatkan variasi mini-batch.
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=image_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=True,
    )

    # Generator validasi tidak diacak agar hasil evaluasi dapat direproduksi.
    validation_generator = evaluation_datagen.flow_from_directory(
        validation_dir,
        target_size=image_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )

    # Generator test tidak diacak karena urutan label diperlukan untuk confusion matrix.
    test_generator = evaluation_datagen.flow_from_directory(
        test_dir,
        target_size=image_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )

    return train_generator, validation_generator, test_generator
