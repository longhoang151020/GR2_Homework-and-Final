import plotly.graph_objects as go
import streamlit as st

from core.data import SPLITS, load_split, split_summary, top_ngrams
from core.theme import LABEL_COLORS, LABELS
from core.ui import fmt_int, kpi_card, kpi_row, note, page_header, plot, section, state

page_header("Khám phá dữ liệu",
            "Phân bố nhãn, độ dài câu và các từ phổ biến của từng lớp trong bộ UIT-VSFC sau tiền xử lý.",
            "Dữ liệu")

summ = split_summary()
if summ.empty:
    state("Chưa có dữ liệu", "Không tìm thấy <code>data/processed/train.csv</code>, <code>validation.csv</code>, "
          "<code>test.csv</code>. Hãy chạy notebook 02 để tạo.", kind="warn", icon="box")
    st.stop()

# Hàng KPI
cards = [kpi_card(f"Tập {r.split}", fmt_int(r.n), f"{r.n / summ.n.sum() * 100:.1f}% tổng số câu") for r in summ.itertuples()]
cards.append(kpi_card("Tổng số câu", fmt_int(summ.n.sum()), "Sau khử trùng lặp"))
kpi_row(cards, 4)
note("Tính từ <code>data/processed/</code>. Dev = <code>validation.csv</code>.")

# Phân bố nhãn
section("Phân bố nhãn theo tập", "Tỉ lệ phần trăm từng nhãn trong train / dev / test (số câu khi rê chuột).")
fig = go.Figure()
for lab in LABELS:
    pct = summ[lab] / summ["n"] * 100
    fig.add_bar(name=lab, y=summ["split"], x=pct, orientation="h", marker_color=LABEL_COLORS[lab],
                text=[f"{p:.1f}%" for p in pct], textposition="inside", insidetextanchor="middle",
                textfont=dict(color="#FFFFFF"), customdata=summ[lab],
                hovertemplate="%{y} · " + lab + ": %{customdata} câu (%{x:.1f}%)<extra></extra>")
fig.update_layout(barmode="stack", xaxis=dict(range=[0, 100], ticksuffix="%", showgrid=True),
                  yaxis=dict(autorange="reversed", showgrid=False), bargap=0.4,
                  uniformtext=dict(minsize=11, mode="hide"), legend=dict(traceorder="normal"))
plot(fig, 260)
neu = summ["Trung tính"] / summ["n"] * 100
note(f"Nhãn trung tính chỉ chiếm {neu.min():.1f}–{neu.max():.1f}% mỗi tập nên nhãn % có thể bị ẩn; rê chuột để xem số câu.")

# Độ dài câu
section("Phân bố độ dài câu", "Số token sau tách từ (cột seg), theo nhãn.")
split = st.segmented_control("Tập dữ liệu", list(SPLITS), default="Train", key="len_split")
df = load_split(split or "Train")
fig = go.Figure()
for lab in LABELS:
    v = df.loc[df["label_name"] == lab, "n_tokens"]
    fig.add_box(y=v, name=lab, marker_color=LABEL_COLORS[lab], line=dict(color=LABEL_COLORS[lab], width=1.5),
                fillcolor="rgba(0,0,0,0)", boxmean=True, marker=dict(size=3, opacity=0.5), showlegend=False)
fig.update_layout(yaxis_title="Số token", xaxis=dict(showgrid=False))
plot(fig, 380)
stats = df.groupby("label_name")["n_tokens"].describe().reindex(LABELS)
note(" · ".join(f"{lab}: trung vị {stats.loc[lab, '50%']:.0f}, TB {stats.loc[lab, 'mean']:.1f}, max {stats.loc[lab, 'max']:.0f}"
                for lab in LABELS) + f" (tập {split or 'Train'}). Đường nét đứt trong hộp là giá trị trung bình.")

# Từ phổ biến
section("Từ phổ biến theo lớp", "Đếm n-gram trên cột seg của tập train, đã bỏ dấu câu; không lọc stopword.")
c1, c2 = st.columns([1, 1], gap="medium")
with c1:
    n = st.segmented_control("Loại n-gram", [1, 2, 3], default=1, format_func=lambda x: f"{x}-gram", key="ng_n")
with c2:
    k = st.select_slider("Số mục hiển thị", [10, 15, 20], value=10, key="ng_k")
grams = top_ngrams("Train", n or 1, k)
cols = st.columns(3, gap="medium")
for c, lab in zip(cols, LABELS):
    items = grams[lab][::-1]
    fig = go.Figure(go.Bar(x=[v for _, v in items], y=[w.replace("_", " ") for w, _ in items], orientation="h",
                           marker_color=LABEL_COLORS[lab], text=[fmt_int(v) for _, v in items], textposition="outside",
                           cliponaxis=False, hovertemplate="%{y}: %{x} lần<extra></extra>"))
    top = max([v for _, v in items] or [1])
    fig.update_layout(title=lab, xaxis=dict(showgrid=True, title="Số lần", range=[0, top * 1.22]), yaxis=dict(showgrid=False))
    with c:
        plot(fig, 120 + 26 * k)
note("Dấu gạch dưới của từ ghép (ví dụ sinh_viên) được hiển thị thành khoảng trắng.")
