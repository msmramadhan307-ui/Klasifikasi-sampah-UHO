# Pernyataan Penggunaan Kecerdasan Buatan (AI)

**Proyek:** Klasifikasi Sampah & Optimasi Rute Pengangkutan (Algoritma A*) — Kampus UHO  
**Repositori:** `Klasifikasi-sampah-UHO`

---

## 1. Tujuan Pernyataan

Dokumen ini menyatakan secara terbuka bagaimana alat bantu kecerdasan buatan (AI) digunakan dalam penyusunan kode, integrasi antarmuka, dokumentasi, dan penelusuran masalah teknis pada repositori **Klasifikasi-sampah-UHO**, dengan tetap menjaga tanggung jawab akademik dan teknis sepenuhnya pada pengembang/penulis proyek.

## 2. Bentuk Penggunaan AI

Selama proses pengembangan proyek, AI dimanfaatkan sebagai asisten teknis untuk:
* Membantu merapikan, mengintegrasikan, dan melakukan *debugging* skrip Python (termasuk antarmuka Gradio pada `dashboard_2.py`, alur pelatihan `klasifikasi_sampah.py` / `latih_mobilenetv2_resnet50.py`, serta logika pencarian rute A* berbasis `Project 1_Astar.xlsx`).
* Membantu menyusun dan memperbarui dokumentasi proyek (`README.md`) serta merapikan struktur pesan *commit* dan pengelolaan berkas Git.
* Membantu menganalisis keluaran metrik evaluasi, kurva pelatihan, *confusion matrix*, dan berkas hasil rute (`rute_angkut_semua_titik.csv`, `rute_astar_1_ke_9.csv`, dan `rute_astar_uho.png`).

## 3. Data, Eksperimen, dan Tanggung Jawab Penulis

* **Dataset & Data Graf:** Dataset citra sampah, pembagian data (`split_dataset.py`), serta koordinat UTM dan ruas jalan pada `Project 1_Astar.xlsx` berasal dari data proyek/pengumpulan di lingkungan Kampus UHO.
* **Pelatihan & Pengujian:** Seluruh proses pelatihan model (`MobileNetV2` dan `ResNet50`), pengukuran waktu komputasi, evaluasi pada data uji `uji20`, serta pengujian rute dijalankan oleh penulis dan diverifikasi hasilnya.
* **Akuntabilitas:** Penulis telah meninjau dan menyesuaikan kode serta dokumentasi yang dihasilkan agar sesuai dengan kebutuhan dan kondisi aktual proyek, serta bertanggung jawab penuh atas keakuratan dan penggunaan repositori ini.