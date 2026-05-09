"""Script inferensi untuk klasifikasi penyakit daun tanaman dari satu gambar."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

from dataset_loader import IMAGE_SIZE


# Path default model dan pemetaan kelas hasil training.
DEFAULT_MODEL_PATH = Path("models/resnet50_pso.h5")
DEFAULT_CLASS_INDICES_PATH = Path("models/class_indices.json")


def load_class_labels(class_indices_path: Path) -> list[str]:
    """Memuat label kelas sesuai urutan indeks output model."""

    if not class_indices_path.is_file():
        raise FileNotFoundError(
            f"File class indices tidak ditemukan: {class_indices_path}. "
            "Jalankan train.py terlebih dahulu."
        )

    with class_indices_path.open("r", encoding="utf-8") as file:
        class_indices = json.load(file)

    return [label for label, _ in sorted(class_indices.items(), key=lambda item: item[1])]


def preprocess_leaf_image(image_path: Path) -> np.ndarray:
    """Membaca, resize, dan menormalisasi gambar daun untuk input ResNet50."""

    if not image_path.is_file():
        raise FileNotFoundError(f"File gambar tidak ditemukan: {image_path}")

    loaded_image = image.load_img(image_path, target_size=IMAGE_SIZE)
    image_array = image.img_to_array(loaded_image)
    image_array = image_array / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    return image_array


def predict_leaf_disease(
    image_path: Path,
    model_path: Path = DEFAULT_MODEL_PATH,
    class_indices_path: Path = DEFAULT_CLASS_INDICES_PATH,
) -> tuple[str, float]:
    """Melakukan prediksi penyakit daun dan mengembalikan confidence score."""

    if not model_path.is_file():
        raise FileNotFoundError(
            f"File model tidak ditemukan: {model_path}. Jalankan train.py terlebih dahulu."
        )

    model = load_model(model_path)
    class_labels = load_class_labels(class_indices_path)
    processed_image = preprocess_leaf_image(image_path)

    prediction_probabilities = model.predict(processed_image, verbose=0)[0]
    predicted_index = int(np.argmax(prediction_probabilities))
    predicted_label = class_labels[predicted_index]
    confidence_score = float(prediction_probabilities[predicted_index])

    return predicted_label, confidence_score


def parse_arguments() -> argparse.Namespace:
    """Mendefinisikan argumen command line untuk inferensi gambar daun."""

    parser = argparse.ArgumentParser(description="Prediksi penyakit daun tanaman.")
    parser.add_argument("--image", required=True, help="Path gambar daun yang akan diprediksi.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Path model .h5.")
    parser.add_argument(
        "--class-indices",
        default=str(DEFAULT_CLASS_INDICES_PATH),
        help="Path file class_indices.json.",
    )
    return parser.parse_args()


def main() -> None:
    """Menjalankan proses inferensi dan menampilkan hasil prediksi."""

    args = parse_arguments()
    predicted_label, confidence_score = predict_leaf_disease(
        image_path=Path(args.image),
        model_path=Path(args.model),
        class_indices_path=Path(args.class_indices),
    )

    print("Hasil Prediksi Penyakit Daun")
    print("============================")
    print(f"Kelas prediksi  : {predicted_label}")
    print(f"Confidence score: {confidence_score:.4f}")


if __name__ == "__main__":
    main()
