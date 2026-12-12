# ============================================================
# Pelatihan dan evaluasi MobileNetV2 vs ResNet50 (Google Colab)
# Input : folder hasil split  /content/dataset_split/train dan /test
# Output: model, grafik, confusion matrix, tabel metrik (CSV)
# Tiap blok "# %%" = satu sel di Colab. Jalankan berurutan.
#
# SEBELUM MULAI: Runtime > Change runtime type > T4 GPU
# ============================================================

# %% [Sel 1] Pengaturan  (kedua model memakai pengaturan SAMA)
import os, time, shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix

# --- Lokasi data ---
DATA_DIR  = "/content/dataset_split"
TRAIN_DIR = f"{DATA_DIR}/train"
TEST_DIR  = f"{DATA_DIR}/test"
EXT_DIR   = "/content/uji_eksternal"      # opsional: foto sendiri (uji_eksternal/<kelas>/)
HASIL     = "/content/hasil_pelatihan"    # semua keluaran disimpan di sini

# --- Hiperparameter (CATAT semuanya untuk bagian Metode paper) ---
SEED            = 42
IMG_SIZE        = (224, 224)
BATCH           = 32
VAL_SPLIT       = 0.15     # 15% data latih dipakai sebagai validasi
EPOCH_HEAD      = 10       # tahap 1: hanya melatih lapisan klasifikasi
EPOCH_FINE      = 10       # tahap 2: fine-tuning sebagian lapisan atas
LR_HEAD         = 1e-3
LR_FINE         = 1e-5
FINE_TUNE_LAYERS = 30      # jumlah lapisan teratas yang dibuka saat fine-tuning
PATIENCE        = 4        # early stopping (berdasarkan val_loss)
PAKAI_CLASS_WEIGHT = True  # menangani kelas tidak seimbang (mis. 'trash')
BOBOT_AWAL      = "imagenet"   # bobot pralatih; None hanya untuk uji coba cepat

keras.utils.set_random_seed(SEED)
os.makedirs(HASIL, exist_ok=True)
AUTOTUNE = tf.data.AUTOTUNE

print("TensorFlow :", tf.__version__)
print("GPU        :", tf.config.list_physical_devices("GPU") or "TIDAK ADA (pelatihan akan lambat)")


# %% [Sel 2] Muat data
train_ds = keras.utils.image_dataset_from_directory(
    TRAIN_DIR, validation_split=VAL_SPLIT, subset="training", seed=SEED,
    image_size=IMG_SIZE, batch_size=BATCH, label_mode="categorical")
val_ds = keras.utils.image_dataset_from_directory(
    TRAIN_DIR, validation_split=VAL_SPLIT, subset="validation", seed=SEED,
    image_size=IMG_SIZE, batch_size=BATCH, label_mode="categorical")
test_ds = keras.utils.image_dataset_from_directory(
    TEST_DIR, image_size=IMG_SIZE, batch_size=BATCH,
    label_mode="categorical", shuffle=False)

class_names = train_ds.class_names
NUM_KELAS = len(class_names)
print("Kelas:", class_names)

# bobot kelas: kelas yang jumlahnya sedikit diberi bobot lebih besar
jumlah = [len(os.listdir(os.path.join(TRAIN_DIR, c))) for c in class_names]
total = sum(jumlah)
class_weight = {i: total / (NUM_KELAS * n) for i, n in enumerate(jumlah)}
print("Jumlah latih per kelas:", dict(zip(class_names, jumlah)))
if PAKAI_CLASS_WEIGHT:
    print("Class weight:", {class_names[i]: round(w, 2) for i, w in class_weight.items()})


# %% [Sel 3] Fungsi: bangun model, latih, simpan grafik
PREP = {
    "MobileNetV2": keras.applications.mobilenet_v2.preprocess_input,
    "ResNet50":    keras.applications.resnet50.preprocess_input,
}

def siapkan(ds, nama):
    """Terapkan praproses milik tiap model (skala piksel keduanya berbeda)."""
    prep = PREP[nama]
    return ds.map(lambda x, y: (prep(x), y), num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)

def bangun_model(nama):
    kw = dict(input_shape=IMG_SIZE + (3,), include_top=False, weights=BOBOT_AWAL)
    if nama == "MobileNetV2":
        base = keras.applications.MobileNetV2(**kw)
    else:
        base = keras.applications.ResNet50(**kw)
    base.trainable = False

    inputs = keras.Input(shape=IMG_SIZE + (3,))
    x = layers.RandomFlip("horizontal")(inputs)      # augmentasi: aktif HANYA saat latihan
    x = layers.RandomRotation(0.06)(x)
    x = layers.RandomZoom(0.15)(x)
    x = base(x, training=False)                      # BatchNorm tetap mode inferensi
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(NUM_KELAS, activation="softmax")(x)
    return keras.Model(inputs, outputs, name=nama), base

def gambar_kurva(riwayat, batas_fine, nama):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, (k, judul) in zip(ax, [("accuracy", "Akurasi"), ("loss", "Loss")]):
        a.plot(riwayat[k], label="latih")
        a.plot(riwayat["val_" + k], label="validasi")
        a.axvline(batas_fine - 0.5, color="gray", ls="--", label="mulai fine-tuning")
        a.set_title(f"{nama}: {judul}")
        a.set_xlabel("Epoch"); a.legend()
    plt.tight_layout()
    plt.savefig(f"{HASIL}/kurva_{nama}.png", dpi=200)
    plt.show()

def latih(nama):
    print(f"\n===== Melatih {nama} =====")
    model, base = bangun_model(nama)
    tr, va = siapkan(train_ds, nama), siapkan(val_ds, nama)
    cw = class_weight if PAKAI_CLASS_WEIGHT else None
    es = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=PATIENCE, restore_best_weights=True)
    t0 = time.time()

    # Tahap 1: hanya lapisan klasifikasi
    model.compile(keras.optimizers.Adam(LR_HEAD),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    h1 = model.fit(tr, validation_data=va, epochs=EPOCH_HEAD,
                   class_weight=cw, callbacks=[es], verbose=2)
    selesai1 = len(h1.epoch)

    # Tahap 2: buka sebagian lapisan atas (BatchNorm tetap beku)
    base.trainable = True
    for lap in base.layers[:-FINE_TUNE_LAYERS]:
        lap.trainable = False
    for lap in base.layers:
        if isinstance(lap, layers.BatchNormalization):
            lap.trainable = False
    es2 = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=PATIENCE, restore_best_weights=True)
    model.compile(keras.optimizers.Adam(LR_FINE),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    h2 = model.fit(tr, validation_data=va, epochs=selesai1 + EPOCH_FINE,
                   initial_epoch=selesai1, class_weight=cw, callbacks=[es2], verbose=2)

    waktu = time.time() - t0
    riwayat = {k: h1.history[k] + h2.history[k] for k in h1.history}
    gambar_kurva(riwayat, selesai1, nama)
    path = f"{HASIL}/{nama}.keras"
    model.save(path)
    pd.DataFrame(riwayat).to_csv(f"{HASIL}/riwayat_{nama}.csv", index_label="epoch")
    print(f"Waktu pelatihan {nama}: {waktu:.0f} detik, total epoch: {len(riwayat['loss'])}")
    return dict(model=model, waktu=waktu, epoch=len(riwayat["loss"]), path=path)


# %% [Sel 4] Latih MobileNetV2
hasil = {}
hasil["MobileNetV2"] = latih("MobileNetV2")


# %% [Sel 5] Latih ResNet50
hasil["ResNet50"] = latih("ResNet50")


# %% [Sel 6] Evaluasi pada data uji 20%: metrik + confusion matrix
def gambar_cm(cm, nama, judul):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(NUM_KELAS)); ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticks(range(NUM_KELAS)); ax.set_yticklabels(class_names)
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Sebenarnya"); ax.set_title(judul)
    for i in range(NUM_KELAS):
        for j in range(NUM_KELAS):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout()
    plt.savefig(f"{HASIL}/cm_{nama}.png", dpi=200)
    plt.show()

def evaluasi(nama, ds_mentah, tag):
    model = hasil[nama]["model"]
    ds = siapkan(ds_mentah, nama)
    y_true = np.concatenate([np.argmax(y, axis=1) for _, y in ds])
    model.predict(ds, verbose=0)                    # putaran pemanasan (tidak dihitung)
    t0 = time.time()                                # putaran berikutnya yang diukur
    y_pred = np.argmax(model.predict(ds, verbose=0), axis=1)
    ms = (time.time() - t0) / len(y_true) * 1000    # milidetik per gambar
    lab = list(range(NUM_KELAS))
    lap = classification_report(y_true, y_pred, labels=lab, target_names=class_names,
                                output_dict=True, zero_division=0)
    pd.DataFrame(lap).T.to_csv(f"{HASIL}/laporan_{tag}_{nama}.csv")
    cm = confusion_matrix(y_true, y_pred, labels=lab)
    gambar_cm(cm, f"{tag}_{nama}", f"{nama} - {tag}")
    print(f"\n{nama} ({tag}) - laporan per kelas:")
    print(classification_report(y_true, y_pred, labels=lab, target_names=class_names,
                                digits=4, zero_division=0))
    return dict(
        model=nama, data=tag, jumlah_gambar=len(y_true),
        akurasi=lap["accuracy"],
        precision_macro=lap["macro avg"]["precision"],
        recall_macro=lap["macro avg"]["recall"],
        f1_macro=lap["macro avg"]["f1-score"],
        waktu_latih_detik=round(hasil[nama]["waktu"]),
        total_epoch=hasil[nama]["epoch"],
        ukuran_model_MB=round(os.path.getsize(hasil[nama]["path"]) / 1e6, 1),
        waktu_prediksi_ms_per_gambar=round(ms, 1),
    )

baris = [evaluasi(n, test_ds, "uji20") for n in ("MobileNetV2", "ResNet50")]
tabel = pd.DataFrame(baris)
tabel.to_csv(f"{HASIL}/ringkasan_uji20.csv", index=False)
print("\n=== RINGKASAN (data uji 20%) ===")
print(tabel.to_string(index=False))


# %% [Sel 7] (Opsional) Uji eksternal dengan foto sendiri dari kampus
# Syarat: folder EXT_DIR berisi subfolder dengan nama kelas yang SAMA
# (cardboard, glass, metal, paper, plastic, trash), mis. uji_eksternal/glass/foto1.jpg
if os.path.isdir(EXT_DIR):
    try:
        ext_ds = keras.utils.image_dataset_from_directory(
            EXT_DIR, image_size=IMG_SIZE, batch_size=BATCH, label_mode="categorical",
            shuffle=False, class_names=class_names)
        baris_ext = [evaluasi(n, ext_ds, "eksternal") for n in ("MobileNetV2", "ResNet50")]
        tabel_ext = pd.DataFrame(baris_ext)
        tabel_ext.to_csv(f"{HASIL}/ringkasan_eksternal.csv", index=False)
        print("\n=== RINGKASAN (foto sendiri) ===")
        print(tabel_ext.to_string(index=False))
    except Exception as e:
        print("Uji eksternal gagal:", e)
        print("Pastikan keenam folder kelas ada di", EXT_DIR)
else:
    print("Folder", EXT_DIR, "tidak ditemukan; uji eksternal dilewati.")


# %% [Sel 8] Simpan semua hasil (zip) agar tidak hilang saat sesi Colab berakhir
arsip = shutil.make_archive("/content/hasil_pelatihan", "zip", HASIL)
print("Arsip:", arsip)
try:
    from google.colab import files
    files.download(arsip)
except ImportError:
    pass
# Atau simpan ke Google Drive:
# from google.colab import drive
# drive.mount("/content/drive")
# shutil.copytree(HASIL, "/content/drive/MyDrive/hasil_pelatihan", dirs_exist_ok=True)
