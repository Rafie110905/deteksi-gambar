# Klasifikasi Kerapian Sepatu

Proyek ini membangun sistem klasifikasi citra biner untuk membedakan susunan sepatu **RAPI** dan **BERANTAKAN** menggunakan ekstraksi fitur citra serta machine learning.

## Ringkasan

| Informasi | Rincian |
|---|---|
| Tugas | Klasifikasi citra biner |
| Kelas | Rapi dan Berantakan |
| Dataset aktif | 194 gambar |
| Skema dasar | 14 fitur RGB dan tekstur GLCM |
| Skema lanjutan | 69 fitur citra |
| Model utama | SVM dengan kernel RBF |
| Evaluasi | Leave-One-Out CV atau 10-Fold Stratified CV |

## Alur sistem

```text
flowchart LR
    A[Citra sepatu] --> B[Validasi dan resize]
    B --> C[Ekstraksi fitur]
    C --> D[StandardScaler]
    D --> E[SVM RBF]
    E --> F[Rapi atau Berantakan]
```

## Navigasi

- [Metodologi](metodologi.md) menjelaskan proses data dan pemodelan.
- [Dataset](dataset.md) merangkum komposisi serta struktur data.
- [Notebook Eksperimen](Klasifikasi_Biner_Citra_Sepatu_Rapih_&_Berantakan%20(2).ipynb) menampilkan seluruh eksperimen.
- [Aplikasi](aplikasi.md) menjelaskan cara menjalankan aplikasi Streamlit.

