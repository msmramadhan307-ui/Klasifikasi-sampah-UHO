# Klasifikasi Sampah & Optimasi Rute Pengangkutan (Algoritma A*) — Kampus UHO

Proyek sistem cerdas pengelolaan sampah berbasis **Gradio** yang mengintegrasikan **klasifikasi citra sampah 8 kelas** menggunakan **MobileNetV2** dan **ResNet50** dengan **optimasi rute pengangkutan** menggunakan **Algoritma A\*** berbasis koordinat UTM (`Project 1_Astar.xlsx`).

---

## Ringkasan Fitur & Komponen

* **Klasifikasi Citra Sampah (8 Kelas):** Mengklasifikasikan foto sampah ke dalam 8 kategori (`battery`, `biological`, `cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`) menggunakan **MobileNetV2** dan **ResNet50** (`IMG_SIZE = 224x224`, ambang keyakinan `0.60`), menampilkan perbandingan probabilitas antar-model serta rekomendasi penanganan tiap kelas.
* **Optimasi Rute Pengangkutan (Algoritma A\*):** Memuat data simpul (`NODES`) dan ruas jalan (`EDGES`) dari `Project 1_Astar.xlsx` menggunakan heuristik jarak Euclidean UTM dan bobot jarak (`Jarak_Maps_m`), mendukung mode **Multi-Stop** maupun **Point-to-Point** lengkap dengan visualisasi peta graf, total jarak, estimasi waktu tempuh, dan rincian langkah perjalanan.
* **Pipeline Pelatihan, Pembagian Dataset & Evaluasi:** Mencakup skrip pembagian dataset (`split_dataset.py`), pelatihan dua tahap *head* + *fine-tuning* (`klasifikasi_sampah.py` dan `latih_mobilenetv2_resnet50.py`), pengujian unggah foto (`demo_klasifikasi_upload.py`), serta arsip metrik, hasil rute, dan visualisasi evaluasi.

> **Catatan Bobot Model (`.keras`):** File model `MobileNetV2.keras` (21,9 MB) dan `ResNet50.keras` (210,7 MB) tidak disertakan di repositori karena ukurannya besar serta tercantum dalam `.gitignore`. Model dan artefak pelatihan dapat dihasilkan kembali dengan menjalankan `klasifikasi_sampah.py` (atau `latih_mobilenetv2_resnet50.py`).

---

## Pernyataan Penggunaan AI

Transparansi penggunaan kecerdasan buatan (AI) pada proyek ini didokumentasikan pada berkas [PERNYATAAN_PENGGUNAAN_AI.md](PERNYATAAN_PENGGUNAAN_AI.md).

---

## Struktur Berkas Repositori & Hasil Eksperimen

* `README.md` — Dokumentasi utama proyek, konfigurasi path, hasil evaluasi, dan panduan penggunaan.
* `PERNYATAAN_PENGGUNAAN_AI.md` — Pernyataan transparansi penggunaan alat bantu AI selama pengembangan dan dokumentasi proyek.
* `.gitignore` — Aturan pengecualian Git (mengabaikan `original/`, `__pycache__/`, `*.py[cod]`, `venv/`, `*.h5`, `*.pt`, `*.pth`, `*.keras`, dan `dataset_split/`).
* `dashboard_2.py` — Dashboard utama berbasis **Gradio** (tab klasifikasi sampah 8 kelas & tab optimasi rute A*).
* `klasifikasi_sampah.py` — Skrip *end-to-end* *split* dataset, augmentasi data (`RandomFlip("horizontal_and_vertical")`, `RandomRotation(0.1)`, `RandomZoom((-0.3, 0.1))`, `RandomTranslation(0.1, 0.1)`), pelatihan dua tahap **MobileNetV2** & **ResNet50**, evaluasi `uji20`, penyimpanan artefak ke `/content/drive/MyDrive/DATASET AI/hasil_pelatihan`, serta pengarsipan `/content/hasil_pelatihan.zip`.
* `latih_mobilenetv2_resnet50.py` — Skrip pelatihan dan evaluasi **MobileNetV2** vs **ResNet50** (`SEED = 42`, `IMG_SIZE = (224, 224)`, `BATCH = 32`, `VAL_SPLIT = 0.15`, `EPOCH_HEAD = 10`, `EPOCH_FINE = 10`, `LR_HEAD = 1e-3`, `LR_FINE = 1e-5`, `FINE_TUNE_LAYERS = 30`, `PATIENCE = 4`, `PAKAI_CLASS_WEIGHT = True`).
* `split_dataset.py` — Skrip pemecahan dataset dari `/content/drive/MyDrive/DATASET AI/dataset sampah` menjadi `train` dan `test` (`TEST_RATIO = 0.20`, `SEED = 42`) beserta `split_manifest.csv`.
* `demo_klasifikasi_upload.py` — Skrip pengujian/demo klasifikasi citra via unggah file dengan ambang keyakinan `0.60` dan penyimpanan plot ke `/content/hasil_demo`.
* `algoritma pengangkutan Astar.py` — Skrip eksperimen awal jalur A* multi-stop dan visualisasi graf rute.
* `Project 1_Astar.xlsx` — Berkas Excel data graf dan rute (`NODES`, `EDGES`, `RUTE_ANGKUT_SEMUA_TITIK`, `RUTE_ASTAR_1_ke_9`, `Layer1`, `PHOTOS`, `FEATURE_POINTS`).
* **Berkas Metrik, Hasil Rute & Visualisasi Evaluasi (`hasil_pelatihan/` & direktori hasil):**
  * `ringkasan_uji20.csv`
  * `laporan_uji20_MobileNetV2.csv` & `laporan_uji20_ResNet50.csv`
  * `riwayat_MobileNetV2.csv` & `riwayat_ResNet50.csv`
  * `cm_uji20_MobileNetV2.png` & `cm_uji20_ResNet50.png`
  * `kurva_MobileNetV2.png` & `kurva_ResNet50.png`
  * `rute_angkut_semua_titik.csv`
  * `rute_astar_1_ke_9.csv`
  * `rute_astar_uho.png`

---

## Hasil Evaluasi Model (`uji20` — 1.782 Citra Uji)

### Ringkasan Perbandingan Model

| Model | Dataset Uji | Jumlah Citra | Akurasi | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | Waktu Latih | Epoch | Ukuran Model | Kecepatan Prediksi |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MobileNetV2** | `uji20` | 1.782 | 89,62% (`0.8962`) | `0.8931` | `0.9020` | `0.8967` | 420 detik | 20 | 21,9 MB | 5,8 ms/gambar |
| **ResNet50** | `uji20` | 1.782 | 92,59% (`0.9259`) | `0.9232` | `0.9301` | `0.9259` | 813 detik | 20 | 210,7 MB | 5,2 ms/gambar |

### F1-Score & Support per Kelas (`uji20`)

| Kelas | Support | F1-Score MobileNetV2 | F1-Score ResNet50 |
| :--- | :---: | :---: | :---: |
| `battery` | 151 | `0.9664` | `0.9735` |
| `biological` | 140 | `0.9749` | `0.9821` |
| `cardboard` | 282 | `0.9097` | `0.9433` |
| `glass` | 347 | `0.9049` | `0.9407` |
| `metal` | 186 | `0.8397` | `0.8766` |
| `paper` | 267 | `0.8951` | `0.9219` |
| `plastic` | 319 | `0.8663` | `0.8951` |
| `trash` | 90 | `0.8168` | `0.8743` |

---

## Sumber Path & Konfigurasi

Secara *default*, skrip pada repositori ini menggunakan konfigurasi *path* berikut:

* **Dashboard (`dashboard_2.py`):**
  * Folder model (`.keras`): `/content/drive/MyDrive/DATASET AI/hasil_pelatihan` (dengan *fallback* ke `hasil_pelatihan` di direktori kerja).
  * File Excel rute: `/content/drive/MyDrive/DATASET AI/Project 1_Astar.xlsx` (dengan *fallback* ke `Project 1_Astar.xlsx` di direktori kerja).
* **Pelatihan & Pembagian Dataset (`klasifikasi_sampah.py`, `split_dataset.py`, & `latih_mobilenetv2_resnet50.py`):**
  * Dataset sumber: `/content/drive/MyDrive/DATASET AI/dataset sampah`
  * Folder hasil *split*: `/content/dataset_split` (`train` dan `test`, rasio uji `0.20`)
  * Folder hasil pelatihan (`klasifikasi_sampah.py`): `/content/drive/MyDrive/DATASET AI/hasil_pelatihan` (dan diarsipkan ke `/content/hasil_pelatihan.zip`)
  * Folder hasil pelatihan (`latih_mobilenetv2_resnet50.py`): `/content/hasil_pelatihan` (dan opsional `/content/uji_eksternal` untuk uji foto eksternal)
* **Demo Unggah (`demo_klasifikasi_upload.py`):**
  * Default folder model: `/content/hasil_pelatihan` (dapat diarahkan ke `/content/drive/MyDrive/hasil_pelatihan` setelah *mount* Drive) dan folder keluaran demo: `/content/hasil_demo`.
* **Berkas Hasil Rute & Evaluasi:**
  * `rute_angkut_semua_titik.csv`, `rute_astar_1_ke_9.csv`, `rute_astar_uho.png`, serta berkas metrik/kurva/confusion matrix (`ringkasan_uji20.csv`, `laporan_uji20_MobileNetV2.csv`, `laporan_uji20_ResNet50.csv`, `riwayat_MobileNetV2.csv`, `riwayat_ResNet50.csv`, `cm_uji20_*.png`, `kurva_*.png`).

---

## Instalasi & Cara Menjalankan

### 1. Instalasi Dependensi

```bash
pip install -U gradio openpyxl matplotlib numpy pandas pillow tensorflow scikit-learn
```

### 2. Melatih Model Terlebih Dahulu (Jika File `.keras` Belum Tersedia)

1. *Mount* Google Drive dan pastikan dataset tersedia di `/content/drive/MyDrive/DATASET AI/dataset sampah`:
   ```python
   from google.colab import drive
   drive.mount("/content/drive")
   ```
2. Jalankan `klasifikasi_sampah.py` (disarankan menggunakan GPU di Google Colab) agar model `MobileNetV2.keras` dan `ResNet50.keras` tersimpan ke `/content/drive/MyDrive/DATASET AI/hasil_pelatihan`.

### 3. Menjalankan Dashboard di Google Colab

1. *Mount* Google Drive terlebih dahulu agar *path* `/content/drive/MyDrive/DATASET AI/...` dapat diakses:
   ```python
   from google.colab import drive
   drive.mount("/content/drive")
   ```
2. Pastikan `Project 1_Astar.xlsx` serta model `MobileNetV2.keras` dan `ResNet50.keras` berada pada *path* yang sesuai (atau letakkan secara lokal di folder kerja / sesuaikan variabel `MODEL_DIR` dan `EXCEL_RUTE` pada `dashboard_2.py`).
3. Jalankan `dashboard_2.py` untuk membuka antarmuka Gradio beserta tautan berbagi (`share=True`).

### 4. Menjalankan Secara Lokal

1. *Clone* repositori:
   ```bash
   git clone https://github.com/msmramadhan307-ui/Klasifikasi-sampah-UHO.git
   cd Klasifikasi-sampah-UHO
   ```
2. Pastikan `Project 1_Astar.xlsx` dan folder `hasil_pelatihan/` (`MobileNetV2.keras` & `ResNet50.keras`) tersedia sesuai *path* pada skrip.
3. Jalankan aplikasi:
   ```bash
   python dashboard_2.py
   ```