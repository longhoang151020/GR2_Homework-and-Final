from html import escape

import streamlit as st

from core.model_io import MODEL_NAMES, checkpoint_path, has_checkpoint, predict_one
from core.ui import html, missing_checkpoint, page_header, result_card, state

SAMPLES = [
    "Thầy dạy rất nhiệt tình và dễ hiểu.",
    "Cô giảng bài hay, luôn giải đáp thắc mắc của sinh viên.",
    "Môn học có quá nhiều bài tập, slide khó hiểu.",
    "Phòng học nóng, máy chiếu thường xuyên bị hỏng.",
    "Em không có ý kiến gì thêm.",
    "Thầy dạy hơi nhanh nhưng kiến thức bổ ích.",
]
BOTH = "Cả hai"

# Trạng thái
st.session_state.setdefault("p_text", "")
st.session_state.setdefault("p_result", None)


def use_sample(s):
    st.session_state["p_text"] = s
    st.session_state["p_autorun"] = True


# Tiêu đề trang
page_header("Dự đoán một câu",
            "Nhập một câu phản hồi của sinh viên, chọn mô hình và xem nhãn cảm xúc cùng xác suất của từng lớp.",
            "Suy luận")

left, right = st.columns([7, 5], gap="large")

# Khung nhập
with left:
    with st.container(key="panel_input"):
        text = st.text_area("Câu phản hồi", key="p_text", height=140, max_chars=1000,
                            placeholder="Ví dụ: giảng viên dạy dễ hiểu, nhiệt tình với sinh viên")
        model_choice = st.segmented_control("Mô hình", MODEL_NAMES + [BOTH], default="PhoBERT" if has_checkpoint("PhoBERT") else "BiLSTM",
                                            key="p_model", selection_mode="single")
        run = st.button("Phân tích cảm xúc", type="primary", icon=":material/play_arrow:", width="stretch")
        html('<div class="vs-sample-label">Câu mẫu — bấm để thử nhanh</div>')
        cols = st.columns(2, gap="small")
        for i, s in enumerate(SAMPLES):
            cols[i % 2].button(s, key=f"sample_{i}", on_click=use_sample, args=(s,), width="stretch")

# Kết quả
with right:
    autorun = st.session_state.pop("p_autorun", False)
    models = MODEL_NAMES if model_choice == BOTH else ([model_choice] if model_choice else [])
    if run or autorun:
        if not text.strip():
            st.session_state["p_result"] = {"error": "empty"}
        elif not models:
            st.session_state["p_result"] = {"error": "nomodel"}
        else:
            out = []
            for m in models:
                if not has_checkpoint(m):
                    out.append({"model": m, "missing": True})
                    continue
                slot = st.empty()
                with slot.container():
                    state(f"Đang chạy {m}…", "Lần đầu cần tải mô hình vào bộ nhớ, có thể mất vài giây.", kind="loading", icon="loader")
                try:
                    seg, probs, ms = predict_one(m, text)
                    out.append({"model": m, "probs": probs, "ms": ms, "seg": seg})
                except Exception as e:
                    out.append({"model": m, "fail": f"{type(e).__name__}: {e}"})
                slot.empty()
            st.session_state["p_result"] = {"text": text, "items": out}

    res = st.session_state["p_result"]
    if res is None:
        state("Chưa có kết quả", "Nhập một câu phản hồi ở khung bên trái rồi bấm <b>Phân tích cảm xúc</b>, "
              "hoặc chọn một câu mẫu để thử nhanh.", icon="edit")
    elif res.get("error") == "empty":
        state("Chưa nhập câu phản hồi", "Hãy nhập ít nhất một từ vào ô <b>Câu phản hồi</b> trước khi phân tích.",
              kind="error", icon="alert")
    elif res.get("error") == "nomodel":
        state("Chưa chọn mô hình", "Chọn BiLSTM, PhoBERT hoặc Cả hai rồi bấm phân tích lại.", kind="error", icon="alert")
    else:
        html(f'<div class="vs-note" style="margin:0 0 12px">Câu đã phân tích: <b>{escape(res["text"])}</b></div>')
        for it in res["items"]:
            if it.get("missing"):
                missing_checkpoint(it["model"], checkpoint_path(it["model"]))
            elif it.get("fail"):
                state(f"{it['model']}: lỗi khi suy luận", escape(it["fail"]), kind="error", icon="alert")
            else:
                label = max(it["probs"], key=it["probs"].get)
                result_card(it["model"], label, it["probs"], it["ms"], len(it["seg"].split()))
