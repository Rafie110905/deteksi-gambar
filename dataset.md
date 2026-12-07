# Dataset

## Ringkasan

Dataset aktif berisi 194 citra dengan pembagian kelas yang seimbang:

| Kelas | Jumlah |
|---|---:|
| Rapi | 97 |
| Berantakan | 97 |
| **Total** | **194** |

Sumber aktif aplikasi adalah `dataset_sepatu_dengan_id.csv`, yang memuat 14 fitur numerik beserta satu kolom label.

## Struktur kolom

| Kelompok | Kolom |
|---|---|
| Identitas | `id_gambar` |
| Statistik warna | `mean_r`, `mean_g`, `mean_b`, `std_r`, `std_g`, `std_b`, `skew_r`, `skew_g`, `skew_b` |
| Tekstur GLCM | `energy`, `entropy`, `contrast`, `correlation`, `homogeneity` |
| Target | `label` |

## Kualitas representasi

Perbedaan kerapian dapat terlihat pada distribusi warna, tekstur permukaan, dan pola tepi citra. Karena citra berasal dari kondisi pengambilan nyata, pencahayaan dan sudut pengambilan perlu dipertimbangkan saat mengevaluasi model pada data baru.

```{admonition} Catatan
:class: warning
Akurasi validasi tidak menjamin performa yang sama pada kondisi kamera, pencahayaan, latar belakang, atau orientasi yang belum pernah dilihat model.
```

