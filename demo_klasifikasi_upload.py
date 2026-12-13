
# %% [Sel 1] Pengaturan dan memuat model
import os, io
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from PIL import Image, ImageOps

# Lokasi model hasil pelatihan. Jika disimpan di Google Drive, ganti ke
# "/content/drive/MyDrive/hasil_pelatihan" (jalankan drive.mount dulu).
MODEL_DIR = "/content/hasil_pelatihan"
IMG_SIZE  = (224, 224)     # HARUS sama dengan saat pelatihan
AMBANG    = 0.60           # keyakinan di bawah 60% dianggap "ragu-ragu"
HASIL     = "/content/hasil_demo"
os.makedirs(HASIL, exist_ok=True)

# Urutan kelas HARUS sama dengan saat pelatihan (urutan abjad folder train/).
TRAIN_DIR = "/content/dataset_split/train"
if os.path.isdir(TRAIN_DIR):
    KELAS = sorted(d for d in os.listdir(TRAIN_DIR)
                   if os.path.isdir(os.path.join(TRAIN_DIR, d)))
else:
    KELAS = ["battery", "biological", "cardboard", "glass", "metal", "paper", "plastic", "trash",]
print("Kelas:", KELAS)

# Praproses piksel milik tiap model (skalanya berbeda; jangan ditukar)
PREP = {
    "MobileNetV2": keras.applications.mobilenet_v2.preprocess_input,
    "ResNet50":    keras.applications.resnet50.preprocess_input,
}
MODEL = {
    nama: keras.models.load_model(f"{MODEL_DIR}/{nama}.keras", compile=False)
    for nama in PREP
}
print("Model dimuat:", list(MODEL))


# %% [Sel 2] Fungsi klasifikasi
def baca_gambar(sumber):
    """Baca foto (path atau bytes), perbaiki rotasi EXIF ponsel, ubah ke RGB."""
    if isinstance(sumber, (bytes, bytearray)):
        sumber = io.BytesIO(sumber)
    img = Image.open(sumber)
    img = ImageOps.exif_transpose(img).convert("RGB")
    return img

def prediksi(img_pil, nama):
    # pakai tf.image.resize (bilinear) agar sama dengan alur saat pelatihan
    x = tf.image.resize(np.array(img_pil, dtype="float32"), IMG_SIZE)
    x = PREP[nama](x[None, ...])
    return MODEL[nama].predict(x, verbose=0)[0]

def klasifikasi(daftar):
    """daftar: list of (nama_file, path_atau_bytes)."""
    for nama_file, sumber in daftar:
        img = baca_gambar(sumber)
        hasil = {n: prediksi(img, n) for n in MODEL}

        fig = plt.figure(figsize=(13, 4.2))
        ax = fig.add_subplot(1, 3, 1)
        ax.imshow(img); ax.axis("off"); ax.set_title(nama_file, fontsize=10)

        for k, (n, p) in enumerate(hasil.items(), start=2):
            i = int(np.argmax(p))
            ax = fig.add_subplot(1, 3, k)
            warna = ["#2a9d8f" if j == i else "#bfc5cc" for j in range(len(KELAS))]
            ax.barh(KELAS, p * 100, color=warna)
            ax.invert_yaxis(); ax.set_xlim(0, 100)
            ax.set_xlabel("Keyakinan (%)")
            ragu = "  (ragu-ragu)" if p[i] < AMBANG else ""
            ax.set_title(f"{n}: {KELAS[i]} {p[i]*100:.1f}%{ragu}", fontsize=10)
        plt.tight_layout()
        plt.savefig(f"{HASIL}/demo_{os.path.splitext(nama_file)[0]}.png", dpi=200)
        plt.show()

        a = int(np.argmax(hasil["MobileNetV2"]))
        b = int(np.argmax(hasil["ResNet50"]))
        if a == b:
            print(f"Kedua model sepakat: {KELAS[a]}\n")
        else:
            print(f"Model berbeda pendapat -> MobileNetV2: {KELAS[a]}, "
                  f"ResNet50: {KELAS[b]}\n")


# %% [Sel 3] UNGGAH FOTO lalu klasifikasikan
# Jalankan sel ini setiap kali ingin mengunggah foto baru.
from google.colab import files
unggahan = files.upload()                       # pilih satu atau beberapa foto
klasifikasi([(nama, isi) for nama, isi in unggahan.items()])

