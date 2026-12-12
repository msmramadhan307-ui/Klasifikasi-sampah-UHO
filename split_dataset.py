import os, shutil, random, csv
SRC = "/content/drive/MyDrive/DATASET AI/dataset sampah"
OUT = "/content/dataset_split"
SEED, TEST_RATIO = 42, 0.20

shutil.rmtree(OUT, ignore_errors=True)
rows, summary = [], []
for cls in sorted(os.listdir(SRC)):
    files = os.listdir(os.path.join(SRC, cls))
    stems = sorted(f[:-4] for f in files if f.endswith(".jpg"))
    rng = random.Random(SEED)
    rng.shuffle(stems)
    n_test = round(len(stems) * TEST_RATIO)
    parts = {"test": stems[:n_test], "train": stems[n_test:]}
    for part, items in parts.items():
        dst = os.path.join(OUT, part, cls)
        os.makedirs(dst, exist_ok=True)
        for s in items:
            for ext in (".jpg", ".txt", "_mask.png"):
                p = os.path.join(SRC, cls, s + ext)
                if os.path.exists(p):
                    shutil.copy2(p, dst)
            rows.append((part, cls, s))
    summary.append((cls, len(stems), len(parts["train"]), len(parts["test"])))

with open(os.path.join(OUT, "split_manifest.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["split", "kelas", "nama_file"]); w.writerows(rows)

print(f"{'kelas':<10}{'total':>7}{'train':>7}{'test':>7}")
for c, t, a, b in summary: print(f"{c:<10}{t:>7}{a:>7}{b:>7}")
print(f"{'TOTAL':<10}{sum(s[1] for s in summary):>7}{sum(s[2] for s in summary):>7}{sum(s[3] for s in summary):>7}")
