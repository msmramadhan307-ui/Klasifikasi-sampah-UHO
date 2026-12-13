# %% [Sel 1] Import Library & Muat Data Graf (NODES & EDGES)
import os
import heapq
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

EXCEL_RUTE = "/content/drive/MyDrive/DATASET AI/Project 1_Astar-v4.xlsx"
if not os.path.exists(EXCEL_RUTE):
    from google.colab import files
    print("Upload file Project 1_Astar-v4.xlsx:")
    uploaded_rute = files.upload()
    EXCEL_RUTE = next(iter(uploaded_rute))

xls_rute = pd.ExcelFile(EXCEL_RUTE)
df_nodes = pd.read_excel(xls_rute, sheet_name="NODES")
df_edges = pd.read_excel(xls_rute, sheet_name="EDGES").dropna(subset=["Dari_ID", "Ke_ID"])

print("Jumlah simpul (NODES):", len(df_nodes))
print("Jumlah ruas jalan (EDGES):", len(df_edges))


# %% [Sel 2] Bangun Graf & Implementasi Algoritma A*
coords = {int(r["ID"]): (float(r["X_UTM"]), float(r["Y_UTM"])) for _, r in df_nodes.iterrows()}
names = {int(r["ID"]): str(r["Nama_Lokasi"]) for _, r in df_nodes.iterrows()}

adj = {nid: [] for nid in coords}
edge_lookup = {}
for _, r in df_edges.iterrows():
    u, v, w = int(r["Dari_ID"]), int(r["Ke_ID"]), float(r["Jarak_Maps_m"])
    adj[u].append((v, w))
    edge_lookup[(u, v)] = r

def h_utm(u: int, goal: int) -> float:
    ux, uy = coords[u]
    gx, gy = coords[goal]
    return float(np.hypot(gx - ux, gy - uy))

def astar(start: int, goal: int):
    pq = [(h_utm(start, goal), 0.0, start, [start])]
    best_g = {start: 0.0}
    while pq:
        _, g, curr, path = heapq.heappop(pq)
        if curr == goal:
            return path, g
        for nxt, cost in adj.get(curr, []):
            ng = g + cost
            if ng < best_g.get(nxt, float("inf")):
                best_g[nxt] = ng
                heapq.heappush(pq, (ng + h_utm(nxt, goal), ng, nxt, path + [nxt]))
    return None, float("inf")


# %% [Sel 3] Optimasi Urutan Kunjungan Seluruh Titik (ID 1 -> ... -> ID 9)
START_ID, GOAL_ID = 1, 9
all_ids = sorted(coords.keys())

dist_mat = {u: {} for u in all_ids}
path_mat = {u: {} for u in all_ids}
for u in all_ids:
    for v in all_ids:
        if u == v:
            dist_mat[u][v], path_mat[u][v] = 0.0, [u]
        else:
            path_mat[u][v], dist_mat[u][v] = astar(u, v)

inter = [nid for nid in all_ids if nid not in (START_ID, GOAL_ID)]
n_inter = len(inter)
INF = float("inf")

dp = [[INF] * n_inter for _ in range(1 << n_inter)]
parent = [[-1] * n_inter for _ in range(1 << n_inter)]
for i, nid in enumerate(inter):
    dp[1 << i][i] = dist_mat[START_ID][nid]

for mask in range(1 << n_inter):
    for last in range(n_inter):
        if dp[mask][last] == INF:
            continue
        u = inter[last]
        for nxt_i in range(n_inter):
            if mask & (1 << nxt_i):
                continue
            v = inter[nxt_i]
            nd = dp[mask][last] + dist_mat[u][v]
            nmask = mask | (1 << nxt_i)
            if nd < dp[nmask][nxt_i]:
                dp[nmask][nxt_i] = nd
                parent[nmask][nxt_i] = last

full_mask = (1 << n_inter) - 1
best_total, best_last = INF, -1
for last in range(n_inter):
    u = inter[last]
    tot = dp[full_mask][last] + dist_mat[u][GOAL_ID]
    if tot < best_total:
        best_total, best_last = tot, last

order = [GOAL_ID]
mask, curr = full_mask, best_last
while curr != -1:
    order.append(inter[curr])
    prev = parent[mask][curr]
    mask ^= 1 << curr
    curr = prev
order.append(START_ID)
order.reverse()

expanded_path = [order[0]]
for i in range(len(order) - 1):
    expanded_path.extend(path_mat[order[i]][order[i + 1]][1:])

rows = []
cum_m = 0.0
for i in range(len(expanded_path) - 1):
    u, v = expanded_path[i], expanded_path[i + 1]
    seg_m = float(edge_lookup[(u, v)]["Jarak_Maps_m"])
    cum_m += seg_m
    rows.append({
        "Langkah": i + 1,
        "Dari_ID": u,
        "Dari_Lokasi": names[u],
        "Ke_ID": v,
        "Ke_Lokasi": names[v],
        "Jarak_Segmen_m": seg_m,
        "Jarak_Kumulatif_m": cum_m,
    })

df_rute = pd.DataFrame(rows)
print("Jalur Lengkap:", " -> ".join(map(str, expanded_path)))
print(f"Total Jarak: {best_total:,.0f} meter")
display(df_rute)


# %% [Sel 4] Visualisasi Graf Rute Kampus UHO
short_labels = {
    1: "1: HMJ MSP FPIK",
    2: "2: Parkiran Perikanan",
    3: "3: Magang PPG",
    4: "4: F-MIPA UHO",
    5: "5: Parkiran FKIP",
    6: "6: UPT Bahasa",
    7: "7: FKM UHO",
    8: "8: Gedung Armada Sida",
    9: "9: Parkir Motor FHIL",
    10: "10: Parkir Dosen Akuntansi",
    11: "11: Parkir Dosen Manajemen",
    12: "12: Librarycoffee",
    13: "13: Taman Setapak FIB",
    14: "14: Sekretariat KPH FH",
    15: "15: Tour & Travel Kendari",
}

offsets = {
    1: (12, -4),
    2: (12, 2),
    3: (12, 4),
    4: (0, 14),
    5: (12, -2),
    6: (12, 6),
    7: (-15, 14),
    8: (12, -10),
    9: (12, 8),
    10: (10, -14),
    11: (0, 14),
    12: (-5, -18),
    13: (-125, -4),
    14: (-145, 4),
    15: (12, 2),
}

fig, ax = plt.subplots(figsize=(11.5, 10.5), dpi=180)
ax.set_facecolor("#fafbfc")

for _, e in df_edges.iterrows():
    u, v = int(e["Dari_ID"]), int(e["Ke_ID"])
    x1, y1 = coords[u]
    x2, y2 = coords[v]
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=11, color="#b8bec6", lw=1.15, shrinkA=8, shrinkB=8),
        zorder=1,
    )

for i in range(len(expanded_path) - 1):
    u, v = expanded_path[i], expanded_path[i + 1]
    x1, y1 = coords[u]
    x2, y2 = coords[v]
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=15, color="#d93025", lw=2.6, shrinkA=8, shrinkB=8),
        zorder=3,
    )

for nid, (x, y) in coords.items():
    if nid == START_ID:
        fc, sz = "#1e8e3e", 190
    elif nid == GOAL_ID:
        fc, sz = "#1a73e8", 190
    else:
        fc, sz = "#7e57c2", 130
    ax.scatter(x, y, s=sz, c=fc, edgecolors="#1f2328", linewidths=1.3, zorder=5)

    dx, dy = offsets.get(nid, (10, 6))
    ha = "right" if dx < -20 else ("center" if abs(dx) <= 5 and dy != 0 else "left")
    ax.text(
        x + dx, y + dy,
        short_labels.get(nid, f"{nid}: {names[nid][:20]}"),
        fontsize=8.5, fontweight="bold", color="#1f2328", ha=ha, va="center",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#e0e3e7", alpha=0.88, lw=0.7),
        zorder=6,
    )

xs = [v[0] for v in coords.values()]
ys = [v[1] for v in coords.values()]
ax.set_xlim(min(xs) - 180, max(xs) + 185)
ax.set_ylim(min(ys) - 70, max(ys) + 75)

legend_handles = [
    plt.Line2D([0], [0], color="#d93025", lw=2.6, marker=">", markersize=6, label="Rute Terpilih (A* Multi-Stop)"),
    plt.Line2D([0], [0], color="#b8bec6", lw=1.2, marker=">", markersize=5, label="Ruas Jalan Graf Lainnya"),
    plt.scatter([], [], s=150, c="#1e8e3e", edgecolors="#1f2328", label="Titik Awal (ID 1: HMJ MSP FPIK)"),
    plt.scatter([], [], s=150, c="#1a73e8", edgecolors="#1f2328", label="Titik Akhir (ID 9: Parkir Motor FHIL)"),
    plt.scatter([], [], s=110, c="#7e57c2", edgecolors="#1f2328", label="Titik Pengangkutan Lainnya"),
]
ax.legend(handles=legend_handles, loc="upper left", frameon=True, facecolor="white", edgecolor="#d0d7de", fontsize=8.5)

ax.set_title(
    f"Rute Pengangkutan Sampah Kampus UHO (A* Multi-Stop: {best_total:,.0f} m)",
    fontsize=12.5, fontweight="bold", pad=12, color="#1f2328",
)
ax.set_xlabel("X UTM (meter)", fontsize=10, fontweight="bold")
ax.set_ylabel("Y UTM (meter)", fontsize=10, fontweight="bold")
ax.ticklabel_format(style="plain", useOffset=False, axis="both")
ax.grid(True, linestyle="--", linewidth=0.6, color="#d0d7de", alpha=0.8)

plt.tight_layout()
plt.show()