"""Pipeline pelatihan ResNet50 dengan optimasi hyperparameter menggunakan PSO.

Script ini melakukan seluruh tahapan penelitian: pemuatan dataset, pencarian
hyperparameter, pelatihan final, evaluasi, visualisasi, dan penyimpanan model.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyswarms as ps
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.optimizers import Adam

from dataset_loader import IMAGE_SIZE, create_data_generators


# Konstanta direktori untuk menjaga struktur keluaran eksperimen tetap rapi.
DEFAULT_DATASET_DIR = "dataset"
OUTPUTS_DIR = Path("outputs")
MODELS_DIR = Path("models")
FINAL_MODEL_PATH = MODELS_DIR / "resnet50_pso.h5"
BEST_CHECKPOINT_PATH = MODELS_DIR / "best_resnet50_pso.keras"
RESULTS_PATH = OUTPUTS_DIR / "results.txt"
ACCURACY_PLOT_PATH = OUTPUTS_DIR / "accuracy_plot.png"
LOSS_PLOT_PATH = OUTPUTS_DIR / "loss_plot.png"
CONFUSION_MATRIX_PATH = OUTPUTS_DIR / "confusion_matrix.png"
CLASS_INDICES_PATH = MODELS_DIR / "class_indices.json"

# Parameter PSO sesuai spesifikasi penelitian.
PSO_OPTIONS = {"c1": 0.5, "c2": 0.3, "w": 0.9}
N_PARTICLES = 10
N_ITERATIONS = 10

# Batas ruang pencarian: learning rate, batch size, dan neuron dense layer.
LOWER_BOUNDS = np.array([1e-5, 8, 64])
UPPER_BOUNDS = np.array([1e-3, 64, 512])

# Konfigurasi reproduksibilitas dasar untuk eksperimen akademik.
RANDOM_SEED = 42


def set_global_seed(seed: int = RANDOM_SEED) -> None:
    """Mengatur seed agar hasil eksperimen lebih mudah direplikasi."""

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def ensure_project_directories() -> None:
    """Membuat folder keluaran model dan visualisasi jika belum tersedia."""

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def parse_hyperparameters(position: np.ndarray) -> tuple[float, int, int]:
    """Mengubah posisi partikel PSO menjadi hyperparameter valid.

    Args:
        position: Vektor posisi partikel berisi learning rate, batch size,
            dan jumlah neuron dense layer.

    Returns:
        Tuple learning rate, batch size, dan jumlah neuron dense layer.
    """

    learning_rate = float(position[0])
    batch_size = int(np.clip(round(position[1]), LOWER_BOUNDS[1], UPPER_BOUNDS[1]))
    dense_units = int(np.clip(round(position[2]), LOWER_BOUNDS[2], UPPER_BOUNDS[2]))

    return learning_rate, batch_size, dense_units


def build_resnet50_model(
    num_classes: int,
    learning_rate: float,
    dense_units: int,
    dropout_rate: float = 0.5,
) -> Model:
    """Membangun model klasifikasi berbasis ResNet50 pretrained ImageNet.

    ResNet50 digunakan sebagai feature extractor dengan bobot ImageNet yang
    dibekukan, kemudian ditambahkan classifier dense sesuai hasil optimasi PSO.
    """

    base_model = ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
    )

    # Feature extractor dibekukan agar pelatihan fokus pada lapisan klasifikasi.
    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D(name="global_average_pooling")(x)
    x = Dense(dense_units, activation="relu", name="dense_feature_classifier")(x)
    x = Dropout(dropout_rate, name="dropout_regularization")(x)
    predictions = Dense(num_classes, activation="softmax", name="disease_prediction")(x)

    model = Model(inputs=base_model.input, outputs=predictions, name="resnet50_pso_classifier")
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def evaluate_particle(
    position: np.ndarray,
    dataset_dir: str,
    fitness_epochs: int,
) -> float:
    """Menghitung fitness satu partikel berdasarkan validation loss."""

    learning_rate, batch_size, dense_units = parse_hyperparameters(position)
    train_generator, validation_generator, _ = create_data_generators(
        dataset_dir=dataset_dir,
        batch_size=batch_size,
        image_size=IMAGE_SIZE,
    )

    model = build_resnet50_model(
        num_classes=train_generator.num_classes,
        learning_rate=learning_rate,
        dense_units=dense_units,
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True,
        verbose=0,
    )

    history = model.fit(
        train_generator,
        validation_data=validation_generator,
        epochs=fitness_epochs,
        callbacks=[early_stopping],
        verbose=0,
    )

    validation_loss = min(history.history["val_loss"])

    # Sesi Keras dibersihkan untuk mengurangi akumulasi memori selama PSO.
    tf.keras.backend.clear_session()

    return float(validation_loss)


def pso_objective_function(
    swarm_positions: np.ndarray,
    dataset_dir: str,
    fitness_epochs: int,
) -> np.ndarray:
    """Fungsi objektif PSO yang mengembalikan validation loss setiap partikel."""

    fitness_values = []
    for particle_index, position in enumerate(swarm_positions, start=1):
        learning_rate, batch_size, dense_units = parse_hyperparameters(position)
        print(
            "Evaluasi partikel "
            f"{particle_index}: lr={learning_rate:.8f}, "
            f"batch_size={batch_size}, dense_units={dense_units}"
        )
        fitness_values.append(evaluate_particle(position, dataset_dir, fitness_epochs))

    return np.array(fitness_values)


def optimize_hyperparameters(dataset_dir: str, fitness_epochs: int) -> tuple[float, int, int, float]:
    """Menjalankan Particle Swarm Optimization untuk mencari hyperparameter terbaik."""

    optimizer = ps.single.GlobalBestPSO(
        n_particles=N_PARTICLES,
        dimensions=3,
        options=PSO_OPTIONS,
        bounds=(LOWER_BOUNDS, UPPER_BOUNDS),
    )

    best_cost, best_position = optimizer.optimize(
        pso_objective_function,
        iters=N_ITERATIONS,
        dataset_dir=dataset_dir,
        fitness_epochs=fitness_epochs,
    )

    learning_rate, batch_size, dense_units = parse_hyperparameters(best_position)
    return learning_rate, batch_size, dense_units, float(best_cost)


def save_class_indices(class_indices: dict[str, int]) -> None:
    """Menyimpan pemetaan kelas untuk digunakan kembali pada proses inferensi."""

    with CLASS_INDICES_PATH.open("w", encoding="utf-8") as file:
        json.dump(class_indices, file, indent=4, ensure_ascii=False)


def plot_training_history(history: tf.keras.callbacks.History) -> None:
    """Membuat grafik akurasi dan loss dari proses pelatihan final."""

    plt.figure(figsize=(8, 6))
    plt.plot(history.history["accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title("Grafik Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(ACCURACY_PLOT_PATH, dpi=300)
    plt.close()

    plt.figure(figsize=(8, 6))
    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title("Grafik Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(LOSS_PLOT_PATH, dpi=300)
    plt.close()


def evaluate_final_model(model: Model, test_generator, class_labels: list[str]) -> dict[str, object]:
    """Menghitung metrik evaluasi dan membuat confusion matrix heatmap."""

    test_generator.reset()
    prediction_probabilities = model.predict(test_generator, verbose=1)
    predicted_labels = np.argmax(prediction_probabilities, axis=1)
    true_labels = test_generator.classes

    accuracy = accuracy_score(true_labels, predicted_labels)
    precision = precision_score(true_labels, predicted_labels, average="weighted", zero_division=0)
    recall = recall_score(true_labels, predicted_labels, average="weighted", zero_division=0)
    f1 = f1_score(true_labels, predicted_labels, average="weighted", zero_division=0)
    matrix = confusion_matrix(true_labels, predicted_labels)
    report = classification_report(
        true_labels,
        predicted_labels,
        target_names=class_labels,
        zero_division=0,
    )

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_labels,
        yticklabels=class_labels,
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=300)
    plt.close()

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": matrix,
        "classification_report": report,
    }


def save_results(
    metrics: dict[str, object],
    best_hyperparameters: tuple[float, int, int],
    best_validation_loss: float,
) -> None:
    """Menyimpan ringkasan hasil optimasi dan evaluasi ke results.txt."""

    learning_rate, batch_size, dense_units = best_hyperparameters

    with RESULTS_PATH.open("w", encoding="utf-8") as file:
        file.write("HASIL EVALUASI MODEL RESNET50 + PSO\n")
        file.write("==================================\n\n")
        file.write("Hyperparameter terbaik dari PSO:\n")
        file.write(f"- Learning rate       : {learning_rate:.8f}\n")
        file.write(f"- Batch size          : {batch_size}\n")
        file.write(f"- Dense units         : {dense_units}\n")
        file.write(f"- Best validation loss: {best_validation_loss:.6f}\n\n")
        file.write("Metrik evaluasi pada data test:\n")
        file.write(f"- Accuracy : {metrics['accuracy']:.6f}\n")
        file.write(f"- Precision: {metrics['precision']:.6f}\n")
        file.write(f"- Recall   : {metrics['recall']:.6f}\n")
        file.write(f"- F1-score : {metrics['f1_score']:.6f}\n\n")
        file.write("Confusion Matrix:\n")
        file.write(np.array2string(metrics["confusion_matrix"]))
        file.write("\n\nClassification Report:\n")
        file.write(str(metrics["classification_report"]))


def train_final_model(
    dataset_dir: str,
    learning_rate: float,
    batch_size: int,
    dense_units: int,
    final_epochs: int,
) -> tuple[Model, tf.keras.callbacks.History, object, list[str]]:
    """Melatih model final menggunakan hyperparameter terbaik hasil PSO."""

    train_generator, validation_generator, test_generator = create_data_generators(
        dataset_dir=dataset_dir,
        batch_size=batch_size,
        image_size=IMAGE_SIZE,
    )

    class_labels = list(train_generator.class_indices.keys())
    save_class_indices(train_generator.class_indices)

    model = build_resnet50_model(
        num_classes=train_generator.num_classes,
        learning_rate=learning_rate,
        dense_units=dense_units,
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1,
    )
    model_checkpoint = ModelCheckpoint(
        filepath=BEST_CHECKPOINT_PATH,
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    )

    history = model.fit(
        train_generator,
        validation_data=validation_generator,
        epochs=final_epochs,
        callbacks=[early_stopping, model_checkpoint],
        verbose=1,
    )

    # Checkpoint terbaik dimuat kembali sebelum evaluasi dan penyimpanan model final.
    best_model = load_model(BEST_CHECKPOINT_PATH)
    best_model.save(FINAL_MODEL_PATH)

    return best_model, history, test_generator, class_labels


def parse_arguments() -> argparse.Namespace:
    """Mendefinisikan argumen command line untuk fleksibilitas eksperimen."""

    parser = argparse.ArgumentParser(
        description="Training ResNet50 pretrained ImageNet dengan optimasi PSO."
    )
    parser.add_argument("--dataset-dir", default=DEFAULT_DATASET_DIR, help="Path folder dataset.")
    parser.add_argument(
        "--fitness-epochs",
        type=int,
        default=3,
        help="Jumlah epoch singkat untuk evaluasi fitness PSO.",
    )
    parser.add_argument(
        "--final-epochs",
        type=int,
        default=30,
        help="Jumlah epoch maksimum untuk training final.",
    )
    return parser.parse_args()


def main() -> None:
    """Menjalankan seluruh pipeline optimasi, training, evaluasi, dan visualisasi."""

    args = parse_arguments()
    set_global_seed()
    ensure_project_directories()

    learning_rate, batch_size, dense_units, best_validation_loss = optimize_hyperparameters(
        dataset_dir=args.dataset_dir,
        fitness_epochs=args.fitness_epochs,
    )

    print("Hyperparameter terbaik ditemukan:")
    print(f"Learning rate : {learning_rate:.8f}")
    print(f"Batch size    : {batch_size}")
    print(f"Dense units   : {dense_units}")

    final_model, history, test_generator, class_labels = train_final_model(
        dataset_dir=args.dataset_dir,
        learning_rate=learning_rate,
        batch_size=batch_size,
        dense_units=dense_units,
        final_epochs=args.final_epochs,
    )

    plot_training_history(history)
    metrics = evaluate_final_model(final_model, test_generator, class_labels)
    save_results(
        metrics=metrics,
        best_hyperparameters=(learning_rate, batch_size, dense_units),
        best_validation_loss=best_validation_loss,
    )

    print(f"Model final tersimpan di: {FINAL_MODEL_PATH}")
    print(f"Hasil evaluasi tersimpan di: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
