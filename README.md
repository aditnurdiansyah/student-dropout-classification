# Klasifikasi Status Akademik Mahasiswa dengan Machine Learning non-ANN

> *Predicting student dropout, enrollment, and graduation with six non-neural-network classifiers (Decision Tree, Random Forest, KNN, Logistic Regression, SVM, Gradient Boosting), each compared with default parameters and Grid Search tuning.*

Tugas kelompok mata kuliah **Pengantar Kecerdasan Buatan**. Instruksi tugas: (1) memakai dataset dari Kaggle atau hasil scraping sendiri, dan (2) menggunakan algoritma *machine learning* non-ANN. Proyek ini memprediksi apakah seorang mahasiswa akan **Dropout**, masih **Enrolled**, atau **Graduate**.

## Anggota kelompok 3

| Nama             | NIM        | Kelas |
| ---------------- | ---------- | ----- |
| Adit Nurdiansyah | 3337250023 | A     |
| Muhammad Awwab   | 3337250137 | A     |

## Temuan utama

- **Gradient Boosting** memberi kinerja terbaik: akurasi **77,63%** dan macro-F1 **70,74%** setelah Grid Search (rata-rata 10 split acak).
- **Random Forest** ada di posisi kedua (77,04% dan 68,98%). Selisih akurasinya dengan Gradient Boosting tidak signifikan secara indikatif, tetapi selisih macro-F1-nya konsisten.
- **Manfaat Grid Search berbeda antar-algoritma:** besar pada Decision Tree (+6,41 poin akurasi) dan KNN (+2,29 poin), kecil tetapi konsisten pada Gradient Boosting, dan tidak berarti pada Random Forest dan Logistic Regression.
- Kelas **Enrolled** paling sulit diprediksi (F1 di bawah 0,5 pada semua model). Variabel terpenting adalah capaian akademik semester 1 dan 2, terutama jumlah mata kuliah yang lulus.

## Hasil

Rata-rata dari 10 pembagian data acak (data uji 20%). Nilai ± adalah simpangan baku antar-split.

| Model | Akurasi bawaan (%) | Akurasi Grid Search (%) | Macro-F1 bawaan (%) | Macro-F1 Grid Search (%) |
|---|---|---|---|---|
| Gradient Boosting | 76,78 | 77,63 ± 1,13 | 69,67 | 70,74 ± 1,08 |
| Random Forest | 76,94 | 77,04 ± 0,81 | 68,82 | 68,98 ± 0,99 |
| SVM (RBF) | 75,67 | 76,14 ± 1,01 | 66,98 | 68,21 ± 1,70 |
| Logistic Regression | 76,36 | 76,28 ± 0,83 | 67,54 | 67,38 ± 1,26 |
| Decision Tree | 67,57 | 73,98 ± 1,23 | 61,60 | 66,21 ± 1,10 |
| K-Nearest Neighbors | 69,05 | 71,34 ± 0,94 | 59,97 | 62,52 ± 0,93 |

![Perbandingan model](results/fig_model_comparison.png)

Laporan lengkap (landasan teori, metodologi, pembahasan, dan keterbatasan) ada di folder [`report/`](report/).

## Dataset

**Predict Students' Dropout and Academic Success**: 4.424 mahasiswa, 34 variabel prediktor numerik, dan 3 kelas target (Graduate 49,9%, Dropout 32,1%, Enrolled 17,9%). Tidak ada nilai hilang maupun baris duplikat. Data berasal dari penelitian di Instituto Politécnico de Portalegre, Portugal.

- Kaggle: https://www.kaggle.com/datasets/thedevastator/higher-education-predictors-of-student-retention
- Sumber asli (UCI): https://archive.ics.uci.edu/dataset/697 (lisensi CC BY 4.0 menurut halaman UCI)
- Makalah dataset: https://doi.org/10.3390/data7110146

Berkas yang dipakai berisi 34 variabel, sedangkan dokumentasi UCI menyebut 36 (tanpa kolom `Previous qualification (grade)` dan `Admission grade`). Jika dataset dipakai ulang, mohon cantumkan sumber aslinya.

## Struktur repo

```
student-dropout-classification/
├── README.md
├── requirements.txt
├── student-dropout-classification.py   # program utama
├── data/
│   └── dataset.csv                     # dataset (Kaggle)
├── results/                            # keluaran program
│   ├── results_per_seed.csv            # hasil tiap split
│   ├── summary.csv                     # rata-rata dan simpangan baku
│   ├── paired_tests.csv                # uji t berpasangan
│   ├── confusion_matrices_seed42.json
│   ├── rf_feature_importance_seed42.csv
│   └── fig_*.png                       # grafik
└── report/
    ├── student-dropout-classification-report.docx
    └── student-dropout-classification-report.pdf
```

## Cara menjalankan

Butuh Python 3.10 atau lebih baru. Dari folder utama repo:

```bash
# (opsional) virtual environment
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # Linux / macOS

pip install -r requirements.txt
python student-dropout-classification.py
```

Di Windows, bila `python` tidak mengarah ke instalasi yang benar, gunakan `py` (misalnya `py -m pip install -r requirements.txt`, lalu `py student-dropout-classification.py`).

| Opsi | Fungsi | Bawaan |
|---|---|---|
| `--csv` | lokasi dataset | `data/dataset.csv` |
| `--out` | folder keluaran | `results` |
| `--repeats` | jumlah split acak (maks. 10) | `10` |
| `--max-new` | batasi jumlah seed baru per eksekusi | tidak dibatasi |

Satu split memakan sekitar satu sampai dua menit, jadi 10 split sekitar 10 sampai 15 menit tergantung komputer. Gunakan `--repeats 2` untuk uji cepat. Jika program terhenti di tengah jalan, jalankan lagi: split yang sudah selesai akan dilewati.

## Metodologi singkat

- **Model:** Decision Tree, Random Forest, K-Nearest Neighbors, Logistic Regression, SVM (RBF), dan Gradient Boosting (`HistGradientBoostingClassifier`).
- **Pipeline:** imputer median (hanya pengaman), `StandardScaler` untuk KNN, Logistic Regression, dan SVM, lalu model.
- **Evaluasi:** split 80:20 *stratified*, diulang pada 10 seed acak (42 sampai 51); dilaporkan rata-rata ± simpangan baku.
- **Grid Search:** 5-fold *stratified* cross-validation pada data latih, dengan skor macro-F1 karena kelas tidak seimbang. Data uji tidak dipakai untuk memilih hiperparameter.
- **Metrik:** akurasi, macro-F1, dan F1 per kelas. Perbandingan antar-model memakai uji t berpasangan antar-seed (bersifat indikatif karena split saling tumpang tindih).

## Keterbatasan

- Data berasal dari satu institusi di Portugal, sehingga hasilnya belum tentu berlaku di tempat lain.
- Ketimpangan kelas hanya ditangani lewat pemilihan metrik; pembobotan kelas dan *resampling* tidak diuji.
- Variabel kategorikal (misalnya program studi dan pekerjaan orang tua) diperlakukan sebagai angka.
- Ruang pencarian Grid Search sengaja dibuat terbatas agar waktu komputasi wajar.
- Model memakai capaian sampai semester 2, sehingga cocok sebagai peringatan dini setelah tahun pertama, bukan saat pendaftaran.