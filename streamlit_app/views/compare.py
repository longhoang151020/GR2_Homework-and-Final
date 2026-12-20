from html import escape

import plotly.graph_objects as go
import streamlit as st

from core.data import (accuracy, cached_test_predictions, confusion, get_test_predictions, load_history,
                       load_metrics, macro_f1, metrics_path)
from core.model_io import MODEL_NAMES, checkpoint_path, has_checkpoint
from core.theme import LABEL_COLORS, LABELS, MODEL_COLORS, PRIMARY
from core.ui import badge, fmt_int, html, missing_checkpoint, note, page_header, plot, section, state, table

page_header("So sánh mô hình",
            "Đối chiếu BiLSTM và PhoBERT trên tập test: báo cáo theo lớp, ma trận nhầm lẫn, quá trình huấn luyện "
            "và những câu hai mô hình dự đoán khác nhau.", "Đánh giá")

metrics = {m: load_metrics(m) for m in MODEL_NAMES}
have = [m for m in MODEL_NAMES if metrics[m]]

# Báo cáo theo lớp
section("Classification report (tập test)", "Precision, recall, F1 theo từng lớp. Giá trị tốt hơn giữa hai mô hình được tô đậm.")
if not have:
    state("Chưa có file metrics", "Không tìm thấy <code>results/metrics_bilstm.json</code> hoặc "
          "<code>results/metrics_phobert.json</code>. Hãy chạy notebook 03/04 để tạo.", kind="warn", icon="box")
else:
    rows, rcls = [], []
    keys = LABELS + ["macro avg", "weighted avg"]
    names = {"macro avg": "Macro avg", "weighted avg": "Weighted avg"}
    for k in keys:
        for i, m in enumerate(have):
            r = metrics[m]["test_report"][k]
            cells = []
            for metric in ["precision", "recall", "f1-score"]:
                v = r[metric]
                best = len(have) > 1 and v == max(metrics[x]["test_report"][k][metric] for x in have)
                cells.append((f"{v:.4f}", "best") if best else f"{v:.4f}")
            first = (badge(k) if k in LABELS else f"<b>{names[k]}</b>") if i == 0 else ""
            rows.append([first, f'<span class="vs-dot" style="background:{MODEL_COLORS[m]};margin-right:8px"></span>{m}',
                         *cells, fmt_int(r["support"])])
            rcls.append("sub" if k not in LABELS else "")
    for i, m in enumerate(have):
        rows.append(["<b>Accuracy</b>" if i == 0 else "",
                     f'<span class="vs-dot" style="background:{MODEL_COLORS[m]};margin-right:8px"></span>{m}',
                     "", "", (f"{metrics[m]['test_acc']:.4f}", "best") if len(have) > 1 and metrics[m]["test_acc"] == max(metrics[x]["test_acc"] for x in have) else f"{metrics[m]['test_acc']:.4f}",
                     fmt_int(metrics[m]["test_report"]["macro avg"]["support"])])
        rcls.append("sub")
    table(["Lớp", "Mô hình", "Precision", "Recall", "F1", "Support"], rows, num_cols=(2, 3, 4, 5), row_classes=rcls)
    note("Nguồn: " + ", ".join(f"<code>{metrics[m]['_path']}</code>" for m in have)
         + "".join(f" · Chưa có <code>{metrics_path(m)}</code>" for m in MODEL_NAMES if m not in have))

    # Biểu đồ P/R/F1
    section("So sánh precision / recall / F1 theo lớp")
    cols = st.columns(3, gap="medium")
    for c, (metric, title) in zip(cols, [("precision", "Precision"), ("recall", "Recall"), ("f1-score", "F1")]):
        fig = go.Figure()
        for m in have:
            ys = [metrics[m]["test_report"][l][metric] for l in LABELS]
            fig.add_bar(name=m, x=LABELS, y=ys, marker_color=MODEL_COLORS[m], text=[f"{y:.2f}" for y in ys],
                        textposition="outside", cliponaxis=False,
                        hovertemplate=m + " · %{x}: %{y:.4f}<extra></extra>")
        fig.update_layout(title=title, barmode="group", yaxis=dict(range=[0, 1.1], tickformat=".1f"))
        with c:
            plot(fig, 320)

# Ma trận nhầm lẫn
section("Ma trận nhầm lẫn (tập test)",
        "Tính lại bằng cách chạy checkpoint trên data/processed/test.csv (cột seg). Ô ghi số câu và % theo hàng (nhãn thật).")
ready = [m for m in MODEL_NAMES if has_checkpoint(m)]
pending = [m for m in ready if cached_test_predictions(m) is None]
if pending and not st.session_state.get("cmp_go"):
    state("Chưa có dự đoán trên tập test",
          f"Cần chạy {', '.join(pending)} trên 3.166 câu test (PhoBERT trên CPU có thể mất vài phút). "
          "Kết quả được lưu vào <code>streamlit_app/.cache/</code> để lần sau mở ngay.", icon="info")
    if st.button("Tính ma trận nhầm lẫn", type="primary", icon=":material/calculate:"):
        st.session_state["cmp_go"] = True
        st.rerun()
    preds = {m: cached_test_predictions(m) for m in ready if m not in pending}
else:
    preds = {}
    for m in ready:
        try:
            preds[m] = get_test_predictions(m)
        except Exception as e:
            state(f"{m}: lỗi khi chạy tập test", escape(f"{type(e).__name__}: {e}"), kind="error", icon="alert")

cols = st.columns(2, gap="medium")
for c, m in zip(cols, MODEL_NAMES):
    with c:
        if not has_checkpoint(m):
            missing_checkpoint(m, checkpoint_path(m))
            continue
        p = preds.get(m)
        if p is None:
            continue
        cm = confusion(p)
        pct = cm / cm.sum(axis=1, keepdims=True)
        txt = [[f"{cm[i][j]}<br>{pct[i][j] * 100:.1f}%" for j in range(3)] for i in range(3)]
        fig = go.Figure(go.Heatmap(
            z=pct, x=LABELS, y=LABELS, text=txt, zmin=0, zmax=1,
            colorscale=[[0, "#F8FAFC"], [0.5, "#93C5FD"], [1, PRIMARY]],
            colorbar=dict(title=dict(text="% hàng", side="right"), tickformat=".0%", thickness=10, outlinewidth=0),
            hovertemplate="Thật: %{y}<br>Dự đoán: %{x}<br>%{text}<extra></extra>", xgap=2, ygap=2))
        for i in range(3):
            for j in range(3):
                fig.add_annotation(x=LABELS[j], y=LABELS[i], text=txt[i][j], showarrow=False,
                                   font=dict(size=13, color="#FFFFFF" if pct[i][j] > 0.8 else "#0F172A"))
        fig.update_layout(title=f"{m}", xaxis=dict(title="Nhãn dự đoán", side="bottom", showgrid=False),
                          yaxis=dict(title="Nhãn thật", autorange="reversed", showgrid=False))
        plot(fig, 380)
        acc, mf1 = accuracy(p), macro_f1(p)
        met = metrics.get(m)
        check = ""
        if met:
            ok = abs(acc - met["test_acc"]) < 5e-4 and abs(mf1 - met["test_macro_f1"]) < 5e-4
            n_diff = round(abs(acc - met["test_acc"]) * len(p))
            check = (" · khớp với file metrics" if ok else
                     f" · chênh so với file metrics (accuracy {met['test_acc']:.4f}, macro-F1 {met['test_macro_f1']:.4f}),"
                     f" tương ứng {n_diff} câu; số liệu ở bảng và biểu đồ phía trên vẫn lấy từ file metrics")
        note(f"Tính lại: accuracy {acc:.4f}, macro-F1 {mf1:.4f}{check}.")

# Đường cong huấn luyện
section("Quá trình huấn luyện", "Train: nét liền · Validation: nét đứt. Đọc từ results/tables/*_history.csv.")
hist = {m: load_history(m) for m in MODEL_NAMES}
hh = [m for m in MODEL_NAMES if hist[m] is not None]
if not hh:
    state("Chưa có lịch sử huấn luyện", "Không tìm thấy <code>results/tables/bilstm_history.csv</code> hoặc "
          "<code>phobert_history.csv</code>.", kind="warn", icon="box")
else:
    cols = st.columns(2, gap="medium")
    for c, (key, title, fmt) in zip(cols, [("loss", "Loss", ".2f"), ("acc", "Accuracy", ".0%")]):
        fig = go.Figure()
        for m in hh:
            h = hist[m]
            for split, dash, name in [("train", "solid", "train"), ("val", "dash", "val")]:
                col = f"{split}_{key}"
                if col in h:
                    fig.add_scatter(x=h["epoch"], y=h[col], name=f"{m} · {name}", mode="lines+markers",
                                    line=dict(color=MODEL_COLORS[m], dash=dash, width=2), marker=dict(size=6),
                                    hovertemplate=f"{m} {name} · epoch %{{x}}: %{{y:.4f}}<extra></extra>")
        fig.update_layout(title=title, xaxis=dict(title="Epoch", dtick=1, showgrid=False), yaxis=dict(tickformat=fmt))
        with c:
            plot(fig, 340)
    miss = [m for m in MODEL_NAMES if m not in hh]
    if miss:
        note("Chưa có lịch sử train của: " + ", ".join(miss) + ".")

# Câu dự đoán khác nhau
section("Những câu hai mô hình dự đoán khác nhau", "Trên tập test, lọc theo nhãn thật.")
if len(preds) < 2:
    state("Cần dự đoán của cả hai mô hình",
          "Bảng này cần checkpoint và dự đoán tập test của cả BiLSTM lẫn PhoBERT.", icon="info")
else:
    a, b = preds["BiLSTM"], preds["PhoBERT"]
    diff = a["pred"] != b["pred"]
    d = a.loc[diff, ["sentence", "true"]].copy()
    d["BiLSTM"] = a.loc[diff, "pred"]
    d["PhoBERT"] = b.loc[diff, "pred"]
    d["Đúng"] = [("Cả hai sai" if x != t and y != t else "BiLSTM" if x == t else "PhoBERT")
                 for t, x, y in zip(d["true"], d["BiLSTM"], d["PhoBERT"])]
    n_b = int((d["Đúng"] == "BiLSTM").sum())
    n_p = int((d["Đúng"] == "PhoBERT").sum())
    n_n = int((d["Đúng"] == "Cả hai sai").sum())
    html(f'<div class="vs-grid vs-grid-4">'
         f'<div class="vs-kpi"><div class="vs-kpi-label">Số câu khác nhau</div><div class="vs-kpi-value">{fmt_int(len(d))}</div>'
         f'<div class="vs-kpi-foot">{len(d) / len(a) * 100:.1f}% tập test</div></div>'
         f'<div class="vs-kpi"><div class="vs-kpi-label"><span class="vs-dot" style="background:{MODEL_COLORS["PhoBERT"]}"></span>Chỉ PhoBERT đúng</div><div class="vs-kpi-value">{fmt_int(n_p)}</div></div>'
         f'<div class="vs-kpi"><div class="vs-kpi-label"><span class="vs-dot" style="background:{MODEL_COLORS["BiLSTM"]}"></span>Chỉ BiLSTM đúng</div><div class="vs-kpi-value">{fmt_int(n_b)}</div></div>'
         f'<div class="vs-kpi"><div class="vs-kpi-label">Cả hai đều sai</div><div class="vs-kpi-value">{fmt_int(n_n)}</div></div></div>')
    html('<div style="height:16px"></div>')
    pick = st.segmented_control("Nhãn thật", ["Tất cả"] + LABELS, default="Tất cả", key="cmp_filter")
    view = d if pick in (None, "Tất cả") else d[d["true"] == pick]
    view = view.rename(columns={"sentence": "Câu", "true": "Nhãn thật", "BiLSTM": "BiLSTM dự đoán",
                                "PhoBERT": "PhoBERT dự đoán", "Đúng": "Mô hình đúng"})
    if view.empty:
        state("Không có câu nào", "Không có câu nào thuộc nhãn này mà hai mô hình dự đoán khác nhau.", icon="info")
    else:
        def paint(v):
            return f"color:{LABEL_COLORS[v]};font-weight:600" if v in LABEL_COLORS else ""
        st.dataframe(view.style.map(paint, subset=["Nhãn thật", "BiLSTM dự đoán", "PhoBERT dự đoán"]),
                     width="stretch", hide_index=True, height=420)
        note(f"{fmt_int(len(view))} câu. Dự đoán lấy từ <code>streamlit_app/.cache/test_pred_*.parquet</code>.")
