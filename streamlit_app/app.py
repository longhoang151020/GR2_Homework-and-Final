import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st

from core.model_io import MODEL_NAMES, has_checkpoint
from core.theme import register_plotly_template
from core.ui import html, load_css, tag

# Cấu hình trang
st.set_page_config(page_title="Cảm xúc phản hồi sinh viên · UIT-VSFC", page_icon=":material/insights:",
                   layout="wide", initial_sidebar_state="expanded")
load_css()
register_plotly_template()

# Điều hướng
PAGES = [
    st.Page("views/home.py", title="Trang chủ", icon=":material/home:", default=True),
    st.Page("views/predict.py", title="Dự đoán 1 câu", icon=":material/edit_note:"),
    st.Page("views/batch.py", title="Dự đoán hàng loạt", icon=":material/upload_file:"),
    st.Page("views/compare.py", title="So sánh mô hình", icon=":material/compare_arrows:"),
    st.Page("views/explore.py", title="Khám phá dữ liệu", icon=":material/bar_chart:"),
]
nav = st.navigation(PAGES, position="hidden")

# Sidebar
with st.sidebar:
    html('<div class="vs-brand"><div class="vs-brand-mark">VS</div><div>'
         '<div class="vs-brand-title">Phân tích cảm xúc</div>'
         '<div class="vs-brand-sub">Phản hồi sinh viên · UIT-VSFC</div></div></div>'
         '<div class="vs-nav-label">Chức năng</div>')
    for p in PAGES:
        st.page_link(p)
    rows = "".join(
        f'<div class="vs-side-status-row"><span>{m}</span>'
        f'{tag("Sẵn sàng", "ok") if has_checkpoint(m) else tag("Chưa có checkpoint", "miss")}</div>'
        for m in MODEL_NAMES)
    html(f'<div class="vs-side-status"><div class="vs-nav-label" style="padding:0 0 4px">Mô hình</div>{rows}</div>')

nav.run()
