# Metodologi

## 1. Pra-pemrosesan citra

Setiap citra dikonversi atau diproses sesuai skema fitur yang aktif. Pada skema dasar, gambar dievaluasi dengan statistik warna RGB dan tekstur grayscale. Pada skema lanjutan, citra diubah menjadi ukuran 256 × 256 sebelum diekstraksi.

## 2. Ekstraksi fitur

### Skema 14 fitur

Skema dasar memuat:

- Mean kanal R, G, dan B: 3 fitur.
- Standard deviation kanal R, G, dan B: 3 fitur.
- Skewness kanal R, G, dan B: 3 fitur.
- Energy, entropy, contrast, correlation, dan homogeneity GLCM: 5 fitur.

### Skema 69 fitur

Skema lanjutan memperluas representasi citra dengan warna RGB, HSV, dan CIE Lab; GLCM multi-sudut; arah tepi; Laplacian; Local Binary Pattern; simetri; serta fitur grid 3 × 3.

## 3. Pemodelan

Model utama adalah pipeline:

```text
StandardScaler -> SVM RBF
```

Konfigurasi acuan menggunakan `C = 5.0`, `kernel = "rbf"`, dan `gamma = "scale"`. Skala setiap fitur dinormalkan agar satuan nilai tidak mendominasi proses pelatihan.

## 4. Evaluasi

- Leave-One-Out Cross-Validation digunakan untuk dataset yang berukuran maksimal 300 sampel.
- 10-Fold Stratified Cross-Validation digunakan untuk dataset yang lebih besar.
- Akurasi training juga dihitung untuk melihat selisih dengan akurasi validasi sebagai indikator overfitting.

```text
flowchart TD
    A[Dataset berlabel] --> B[Pipeline preprocessing dan model]
    B --> C[Cross-validation]
    C --> D[Akurasi dan confusion matrix]
    D --> E[Classification report]
```

