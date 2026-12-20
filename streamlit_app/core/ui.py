from html import escape

import streamlit as st

from core.theme import APP_DIR, LABEL_COLORS, LABEL_KEYS, LABELS, PLOTLY_CONFIG

ICONS = {"info": "info", "upload": "upload_file", "edit": "edit_note", "alert": "error",
         "box": "inventory_2", "loader": "progress_activity"}


def html(markup):
    st.html(markup)


# Nạp CSS
def load_css():
    css = (APP_DIR / "assets" / "style.css").read_text(encoding="utf-8")
    st.html(f"<style>{css}</style>")


# Tiêu đề trang
def page_header(title, subtitle, eyebrow=None):
    eb = f'<div class="vs-eyebrow">{escape(eyebrow)}</div>' if eyebrow else ""
    html(f'<div class="vs-page-header">{eb}<h1 class="vs-page-title">{escape(title)}</h1>'
         f'<p class="vs-page-sub">{escape(subtitle)}</p></div>')


# Tiêu đề mục
def section(title, subtitle=None):
    sub = f'<p class="vs-section-sub">{escape(subtitle)}</p>' if subtitle else ""
    html(f'<div class="vs-section"><h2 class="vs-section-title">{escape(title)}</h2>{sub}</div>')


# Badge nhãn
def badge(label, large=False):
    key = LABEL_KEYS.get(label, "neu")
    size = " vs-badge-lg" if large else ""
    return f'<span class="vs-badge vs-badge-{key}{size}">{escape(label)}</span>'


def tag(text, kind=""):
    cls = f" vs-tag-{kind}" if kind else ""
    return f'<span class="vs-tag{cls}">{escape(text)}</span>'


# Thẻ KPI
def kpi_card(label, value, foot="", dot=None):
    d = f'<span class="vs-dot" style="background:{dot}"></span>' if dot else ""
    empty = value is None
    v = "Chưa có dữ liệu" if empty else escape(str(value))
    f = f'<div class="vs-kpi-foot">{foot}</div>' if foot else ""
    return (f'<div class="vs-kpi"><div class="vs-kpi-label">{d}{escape(label)}</div>'
            f'<div class="vs-kpi-value{" is-empty" if empty else ""}">{v}</div>{f}</div>')


def kpi_row(cards, cols=4):
    html(f'<div class="vs-grid vs-grid-{cols}">{"".join(cards)}</div>')


# Thẻ kết quả dự đoán
def result_card(model, label, probs, ms, n_tokens=None):
    color = LABEL_COLORS.get(label, "#1E40AF")
    rows = []
    for lab in LABELS:
        p = probs.get(lab, 0.0)
        rows.append(
            f'<div class="vs-prob"><span class="vs-prob-name">{escape(lab)}</span>'
            f'<div class="vs-prob-track" role="progressbar" aria-label="Xác suất {escape(lab)}" '
            f'aria-valuenow="{p * 100:.1f}" aria-valuemin="0" aria-valuemax="100">'
            f'<div class="vs-prob-fill" style="width:{p * 100:.2f}%;background:{LABEL_COLORS[lab]}"></div></div>'
            f'<span class="vs-prob-val">{p * 100:.1f}%</span></div>')
    tok = f"<span>Số token sau tách từ: {n_tokens}</span>" if n_tokens is not None else ""
    html(
        f'<div class="vs-result" style="--accent:{color}">'
        f'<div class="vs-result-head"><span class="vs-result-model">{escape(model)}</span>{tag("Kết quả dự đoán")}</div>'
        f'<div class="vs-result-main">{badge(label, large=True)}'
        f'<span class="vs-result-conf">Độ tin cậy <b>{probs.get(label, 0) * 100:.1f}%</b></span></div>'
        f'{"".join(rows)}'
        f'<div class="vs-result-foot"><span>Thời gian suy luận: <b>{ms:.1f} ms</b> (gồm tiền xử lý)</span>{tok}</div>'
        f'</div>')


# Trạng thái rỗng / tải / lỗi
def state(title, text, kind="empty", icon="info"):
    cls = {"empty": "", "error": " vs-state-error", "warn": " vs-state-warn", "loading": " vs-state-loading"}[kind]
    sk = '<div class="vs-skeleton"></div><div class="vs-skeleton" style="max-width:220px"></div>' if kind == "loading" else ""
    html(f'<div class="vs-state{cls}" role="{"alert" if kind == "error" else "status"}">'
         f'<div class="vs-state-icon"><span class="vs-ms" aria-hidden="true">{ICONS.get(icon, "info")}</span></div>'
         f'<p class="vs-state-title">{escape(title)}</p><p class="vs-state-text">{text}</p>{sk}</div>')


def missing_checkpoint(model, path):
    state(f"{model}: chưa có checkpoint",
          f"Không tìm thấy file mô hình trong <code>{escape(path)}</code>. "
          "Hãy huấn luyện mô hình (notebook 03/04) hoặc chép checkpoint vào thư mục này rồi tải lại trang. "
          "Các phần khác của ứng dụng vẫn dùng được.", kind="warn", icon="box")


def note(text):
    html(f'<div class="vs-note">{text}</div>')


# Bảng HTML
def table(headers, rows, num_cols=(), row_classes=None):
    th = "".join(f'<th class="{"num" if i in num_cols else ""}">{escape(h)}</th>' for i, h in enumerate(headers))
    body = []
    for r_i, r in enumerate(rows):
        rc = f' class="{row_classes[r_i]}"' if row_classes and row_classes[r_i] else ""
        tds = []
        for i, c in enumerate(r):
            cls = []
            if i in num_cols:
                cls.append("num")
            if isinstance(c, tuple):
                c, extra = c
                cls.append(extra)
            tds.append(f'<td class="{" ".join(cls)}">{c}</td>')
        body.append(f"<tr{rc}>{''.join(tds)}</tr>")
    html(f'<div class="vs-table-wrap"><table class="vs-table"><thead><tr>{th}</tr></thead>'
         f'<tbody>{"".join(body)}</tbody></table></div>')


def plot(fig, height=360):
    fig.update_layout(height=height)
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)


def fmt_pct(x, digits=2):
    return None if x is None else f"{x * 100:.{digits}f}%"


def fmt_int(n):
    return f"{int(n):,}".replace(",", ".")
