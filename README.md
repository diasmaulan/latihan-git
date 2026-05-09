# Klasifikasi Penyakit Daun Tanaman Menggunakan ResNet50 dan Particle Swarm Optimization

Project ini merupakan pipeline deep learning lengkap untuk klasifikasi penyakit daun tanaman. Model menggunakan **TensorFlow/Keras**, arsitektur **ResNet50 pretrained ImageNet** sebagai feature extractor, serta **Particle Swarm Optimization (PSO)** dari library `pyswarms` untuk mencari hyperparameter terbaik.

## Struktur Project

```text
.
├── dataset/
│   ├── train/
│   ├── validation/
│   └── test/
├── dataset_loader.py
├── train.py
├── predict.py
├── requirements.txt
├── README.md
├── models/
└── outputs/
```

Setiap subfolder `train`, `validation`, dan `test` harus berisi folder kelas. Contoh:

```text
dataset/train/healthy/
dataset/train/leaf_rust/
dataset/train/powdery_mildew/
```

## Cara Install

1. Buat virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Install dependency.

```bash
pip install -r requirements.txt
```

3. Siapkan dataset dengan struktur berikut.

```text
dataset/
├── train/
├── validation/
└── test/
```

## Cara Training

Jalankan training lengkap dengan perintah berikut:

```bash
python train.py --dataset-dir dataset
```

Parameter opsional:

```bash
python train.py --dataset-dir dataset --fitness-epochs 3 --final-epochs 30
```

Keterangan:

- `--fitness-epochs` adalah jumlah epoch singkat untuk menghitung fitness PSO.
- `--final-epochs` adalah jumlah epoch maksimum untuk training final setelah hyperparameter terbaik diperoleh.

Output training:

- Model final: `models/resnet50_pso.h5`
- Checkpoint terbaik: `models/best_resnet50_pso.keras`
- Pemetaan kelas: `models/class_indices.json`
- Hasil evaluasi: `outputs/results.txt`
- Grafik accuracy: `outputs/accuracy_plot.png`
- Grafik loss: `outputs/loss_plot.png`
- Confusion matrix heatmap: `outputs/confusion_matrix.png`

## Cara Testing dan Evaluasi

Evaluasi otomatis dijalankan setelah training final selesai. Script `train.py` akan menghitung metrik berikut pada data `dataset/test/`:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Classification report

Semua hasil numerik disimpan otomatis ke file:

```text
outputs/results.txt
```

## Cara Inferensi Gambar Baru

Setelah training selesai dan model tersedia, jalankan:

```bash
python predict.py --image path/ke/gambar_daun.jpg
```

Jika ingin menentukan path model dan class indices secara eksplisit:

```bash
python predict.py \
  --image path/ke/gambar_daun.jpg \
  --model models/resnet50_pso.h5 \
  --class-indices models/class_indices.json
```

Output inferensi menampilkan:

- Kelas penyakit hasil prediksi
- Confidence score

## Metodologi ResNet50 + PSO

### ResNet50 sebagai Feature Extractor

ResNet50 adalah arsitektur convolutional neural network dengan konsep residual learning. Pada project ini, ResNet50 menggunakan bobot pretrained ImageNet dan `include_top=False`, sehingga bagian fully connected asli ImageNet tidak digunakan. Lapisan ResNet50 dibekukan agar berperan sebagai ekstraktor fitur visual daun, seperti pola warna, tekstur bercak, tepi lesi, dan struktur permukaan daun.

Setelah fitur diekstraksi oleh ResNet50, project menambahkan beberapa lapisan klasifikasi:

1. `GlobalAveragePooling2D` untuk merangkum feature map.
2. `Dense` dengan jumlah neuron hasil optimasi PSO.
3. `Dropout` untuk mengurangi overfitting.
4. `Dense softmax` untuk menghasilkan probabilitas setiap kelas penyakit.

### Particle Swarm Optimization untuk Hyperparameter Tuning

Particle Swarm Optimization adalah algoritma optimasi berbasis populasi yang terinspirasi dari perilaku kawanan. Setiap partikel merepresentasikan kandidat hyperparameter. Pada setiap iterasi, partikel memperbarui posisinya berdasarkan pengalaman terbaik individu dan pengalaman terbaik global.

Project ini mengoptimasi tiga hyperparameter utama:

- Learning rate
- Batch size
- Jumlah neuron dense layer

Konfigurasi PSO yang digunakan:

| Parameter | Nilai |
| --- | ---: |
| `c1` | 0.5 |
| `c2` | 0.3 |
| `w` | 0.9 |
| `n_particles` | 10 |
| `iterations` | 10 |

Fitness function menggunakan **validation loss**. Semakin kecil validation loss, semakin baik kandidat hyperparameter tersebut. Setelah PSO selesai, hyperparameter terbaik digunakan untuk training final model.

## Konfigurasi Augmentasi dan Preprocessing

Dataset dibaca menggunakan `ImageDataGenerator` dengan konfigurasi data latih berikut:

- `rescale=1./255`
- `rotation_range=20`
- `zoom_range=0.2`
- `horizontal_flip=True`

Data validasi dan test hanya menggunakan `rescale=1./255`. Seluruh gambar di-resize menjadi **224x224** piksel agar sesuai dengan input standar ResNet50.

## Catatan Reproduksibilitas

- Pastikan nama folder kelas konsisten pada `train`, `validation`, dan `test`.
- Jalankan training pada GPU jika tersedia karena PSO akan melatih beberapa model kandidat.
- Jika dataset berukuran besar, proses PSO dapat memerlukan waktu lama karena menggunakan 10 partikel dan 10 iterasi.
