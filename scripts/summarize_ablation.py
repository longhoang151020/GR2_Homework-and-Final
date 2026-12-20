import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "ablation"
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

LABELS = {
    "full": "Đầy đủ (seed 42)", "seed1": "Đầy đủ (seed 1)", "seed2": "Đầy đủ (seed 2)",
    "uni": "LSTM một chiều", "pool_last": "Gộp bằng trạng thái cuối", "pool_mean": "Chỉ mean pooling",
    "pool_max": "Chỉ max pooling", "nodropout": "Bỏ dropout (0,4 → 0)",
    "noseg": "Bỏ tách từ (đơn vị là âm tiết)", "nonorm": "Bỏ chuẩn hóa văn bản",
    "nodedup": "Bỏ loại trùng, xung đột nhãn và rò rỉ", "noweight": "Không dùng trọng số lớp",
    "balanced": "Trọng số balanced",
}

runs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in RES.glob("*.json") if p.stem in LABELS}
rows = []
for name, label in LABELS.items():
    if name not in runs:
        continue
    r = runs[name]
    rows.append(dict(name=name, cau_hinh=label, so_tham_so=r["params"], tu_dien=r["vocab_size"], epoch_tot_nhat=r["best_epoch"],
                     val_macro_f1=r["val_macro_f1"], test_acc=r["test_acc"], test_macro_f1=r["test_macro_f1"],
                     f1_tieu_cuc=r["test_f1_neg"], f1_trung_tinh=r["test_f1_neu"], f1_tich_cuc=r["test_f1_pos"],
                     p_trung_tinh=r["test_p_neu"], r_trung_tinh=r["test_r_neu"], so_cau_doan_trung_tinh=r["n_pred_neu"],
                     oov_test=r["test_oov"]))
df = pd.DataFrame(rows)
if "full" in runs:
    df["chenh_lech"] = df["test_macro_f1"] - runs["full"]["test_macro_f1"]
df.to_csv(RES / "ablation_results.csv", index=False, encoding="utf-8-sig")

seeds = df[df["name"].isin(["full", "seed1", "seed2"])]
if len(seeds) == 3:
    agg = seeds[["val_macro_f1", "test_acc", "test_macro_f1", "f1_trung_tinh"]].agg(["mean", "std"])
    agg.to_csv(RES / "seed_variation.csv", encoding="utf-8-sig")
    print((agg * 100).round(2))
    lo, hi = seeds["test_macro_f1"].min(), seeds["test_macro_f1"].max()

    var = df[~df["name"].isin(["full", "seed1", "seed2"])].sort_values("chenh_lech")
    fig, ax = plt.subplots(figsize=(8, 5))
    base = runs["full"]["test_macro_f1"]
    ax.axvspan((lo - base) * 100, (hi - base) * 100, color="0.85", label="Dao động giữa 3 seed")
    ax.barh(var["cau_hinh"], var["chenh_lech"] * 100, color=["#c0392b" if v < 0 else "#2e86c1" for v in var["chenh_lech"]])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Chênh lệch macro-F1 test so với cấu hình đầy đủ (điểm)")
    ax.legend(loc="lower right")
    plt.tight_layout(); plt.savefig(FIG / "ablation_bilstm.png", dpi=150)

pd.set_option("display.width", 200)
show = df[["cau_hinh", "so_tham_so", "tu_dien", "val_macro_f1", "test_acc", "test_macro_f1", "f1_trung_tinh"] + (["chenh_lech"] if "chenh_lech" in df else [])].copy()
for c in ["val_macro_f1", "test_acc", "test_macro_f1", "f1_trung_tinh", "chenh_lech"]:
    if c in show:
        show[c] = (show[c] * 100).round(2)
print(show.to_string(index=False))
