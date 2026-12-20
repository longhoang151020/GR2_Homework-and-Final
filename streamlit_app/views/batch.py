import io
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.model_io import MODEL_NAMES, checkpoint_path, has_checkpoint, predict_segs, preprocess
from core.theme import LABEL_COLORS, LABEL_TINTS, LABELS
from core.ui import fmt_int, html, kpi_card, kpi_row, missing_checkpoint, page_header, plot, section, state

BOTH = "Cả hai"
TEXT_HINTS = ("sentence", "text", "câu", "cau", "feedback", "noi_dung", "nội dung", "phan_hoi", "phản hồi")
MAX_ROWS = 5000
CHUNK = 32


# Đọc file
def read_upload(f):
    raw = f.getvalue().decode("utf-8-sig", errors="replace")
    if f.name.lower().endswith(".csv"):
        return pd.read_csv(io.StringIO(raw), sep=None, engine="python", keep_default_na=False, dtype=str)
    lines = [l.strip() for l in raw.splitlines()]
    return pd.DataFrame({"text": [l for l in lines if l]})


def guess_col(df):
    cols = {str(c).strip().lower(): c for c in df.columns}
    for h in TEXT_HINTS:
        if h in cols:
            return cols[h]
    lens = {c: df[c].astype(str).str.len().mean() for c in df.columns}
    return max(lens, key=lens.get)


# Tiêu đề trang
page_header("Dự đoán hàng loạt",
            "Tải lên file CSV hoặc TXT chứa nhiều câu phản hồi, chạy mô hình cho toàn bộ và tải kết quả về dạng CSV.",
            "Suy luận")

# Khung nhập
with st.container(key="panel_batch"):
    up = st.file_uploader("File dữ liệu", type=["csv", "txt"],
                          help="CSV: có một cột chứa câu phản hồi. TXT: mỗi dòng một câu. Mã hoá UTF-8.")
    df_in, err = None, None
    if up is not None:
        try:
            df_in = read_upload(up)
            if df_in.empty or len(df_in.columns) == 0:
                err = "File không có dòng dữ liệu nào."
        except Exception as e:
            err = f"Không đọc được file: {type(e).__name__}: {e}"
    c1, c2 = st.columns([1, 1], gap="medium")
    with c1:
        col = None
        if df_in is not None and not err:
            cols = list(df_in.columns)
            col = st.selectbox("Cột văn bản", cols, index=cols.index(guess_col(df_in)))
        else:
            st.selectbox("Cột văn bản", ["— tải file lên trước —"], disabled=True)
    with c2:
        model_choice = st.segmented_control("Mô hình", MODEL_NAMES + [BOTH],
                                            default="PhoBERT" if has_checkpoint("PhoBERT") else "BiLSTM", key="b_model")
    run = st.button("Chạy dự đoán", type="primary", icon=":material/play_arrow:",
                    disabled=df_in is None or bool(err) or not model_choice)

# Trạng thái đầu vào
if err:
    state("Không đọc được file", f"{err}<br>Hãy kiểm tra file là CSV/TXT mã hoá UTF-8.", kind="error", icon="alert")
elif df_in is None and "b_result" not in st.session_state:
    state("Chưa có file", "Kéo thả hoặc chọn một file <b>.csv</b> (có cột chứa câu phản hồi) hoặc <b>.txt</b> (mỗi dòng một câu). "
          f"Tối đa {fmt_int(MAX_ROWS)} câu mỗi lần.", icon="upload")
elif df_in is not None and not run and "b_result" not in st.session_state:
    section("Xem trước dữ liệu", f"{fmt_int(len(df_in))} dòng · {len(df_in.columns)} cột. Chọn cột văn bản rồi bấm Chạy dự đoán.")
    st.dataframe(df_in.head(10), width="stretch", hide_index=True)

# Chạy mô hình
if run:
    models = MODEL_NAMES if model_choice == BOTH else [model_choice]
    ready = [m for m in models if has_checkpoint(m)]
    missing = [m for m in models if not has_checkpoint(m)]
    texts = df_in[col].astype(str).str.strip()
    keep = texts != ""
    data = df_in[keep].head(MAX_ROWS).reset_index(drop=True)
    sentences = texts[keep].head(MAX_ROWS).tolist()
    if not sentences:
        st.session_state["b_result"] = {"error": "Cột đã chọn không có câu nào khác rỗng."}
    elif not ready:
        st.session_state["b_result"] = {"missing": missing}
    else:
        try:
            total = len(sentences) * (1 + len(ready))
            done = 0
            bar = st.progress(0.0, text="Đang tách từ…")
            t0 = time.perf_counter()
            segs = []
            for i in range(0, len(sentences), CHUNK):
                segs += preprocess(sentences[i:i + CHUNK])
                done += len(sentences[i:i + CHUNK])
                bar.progress(done / total, text=f"Đang tách từ… {fmt_int(len(segs))}/{fmt_int(len(sentences))} câu")
            out = data.copy()
            for m in ready:
                probs = []
                bar.progress(done / total, text=f"Đang tải {m}…")
                for i in range(0, len(segs), CHUNK):
                    probs += predict_segs(m, segs[i:i + CHUNK])
                    done += len(segs[i:i + CHUNK])
                    bar.progress(done / total, text=f"Đang chạy {m}… {fmt_int(len(probs))}/{fmt_int(len(segs))} câu")
                out[f"{m}_nhan"] = [max(p, key=p.get) for p in probs]
                out[f"{m}_do_tin_cay"] = [round(max(p.values()), 4) for p in probs]
                for lab in LABELS:
                    out[f"{m}_P({lab.lower()})"] = [round(p[lab], 4) for p in probs]
            bar.empty()
            st.session_state["b_result"] = {"df": out, "col": col, "models": ready, "missing": missing,
                                            "seconds": time.perf_counter() - t0, "name": up.name,
                                            "truncated": int(keep.sum()) > MAX_ROWS}
        except Exception as e:
            st.session_state["b_result"] = {"error": f"{type(e).__name__}: {e}"}

# Kết quả
res = st.session_state.get("b_result")
if res:
    if res.get("error"):
        state("Không chạy được dự đoán", res["error"], kind="error", icon="alert")
    elif "df" not in res:
        for m in res.get("missing", []):
            missing_checkpoint(m, checkpoint_path(m))
    else:
        out, models = res["df"], res["models"]
        for m in res["missing"]:
            missing_checkpoint(m, checkpoint_path(m))
        section("Kết quả", f"File {res['name']} · {fmt_int(len(out))} câu · {res['seconds']:.1f} giây"
                + (f" · chỉ xử lý {fmt_int(MAX_ROWS)} câu đầu" if res["truncated"] else ""))
        for m in models:
            counts = out[f"{m}_nhan"].value_counts()
            cards = [kpi_card(f"{m} · Tổng số câu", fmt_int(len(out)))]
            cards += [kpi_card(lab, fmt_int(counts.get(lab, 0)), f"{counts.get(lab, 0) / len(out) * 100:.1f}% số câu",
                               LABEL_COLORS[lab]) for lab in LABELS]
            kpi_row(cards, 4)
            html('<div style="height:16px"></div>')

        left, right = st.columns([7, 5], gap="large")
        with right:
            fig = go.Figure()
            for lab in LABELS:
                ys = [int((out[f"{m}_nhan"] == lab).sum()) for m in models]
                fig.add_bar(name=lab, x=models, y=ys, marker_color=LABEL_COLORS[lab], text=ys, textposition="outside",
                            cliponaxis=False, hovertemplate="%{x} · " + lab + ": %{y} câu<extra></extra>")
            fig.update_layout(title="Phân bố nhãn dự đoán", barmode="group", yaxis_title="Số câu")
            plot(fig, 380)
        with left:
            show_cols = [res["col"]] + [f"{m}_nhan" for m in models] + [f"{m}_do_tin_cay" for m in models]
            view = out[show_cols].rename(columns={res["col"]: "Câu phản hồi", **{f"{m}_nhan": f"Nhãn {m}" for m in models},
                                                 **{f"{m}_do_tin_cay": f"Độ tin cậy {m}" for m in models}})

            def paint(v):
                return f"color:{LABEL_COLORS[v]};background-color:{LABEL_TINTS[v]};font-weight:600" if v in LABEL_COLORS else ""

            styled = view.style.map(paint, subset=[f"Nhãn {m}" for m in models]).format(
                {f"Độ tin cậy {m}": "{:.1%}" for m in models})
            st.dataframe(styled, width="stretch", hide_index=True, height=380)

        st.download_button("Tải kết quả (CSV)", out.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"ket_qua_{res['name'].rsplit('.', 1)[0]}.csv", mime="text/csv",
                           type="primary", icon=":material/download:")
