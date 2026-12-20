import streamlit as st

from core.data import load_json, load_metrics, metrics_path, split_summary
from core.model_io import MODEL_NAMES, checkpoint_path, has_checkpoint
from core.theme import LABEL_COLORS, LABELS, MODEL_COLORS
from core.ui import badge, fmt_int, fmt_pct, html, kpi_card, kpi_row, note, section, tag

# Hero
html(
    '<div class="vs-hero">'
    '<div class="vs-eyebrow">Đồ án GR2 · Xử lý ngôn ngữ tự nhiên</div>'
    '<h1>Phân loại cảm xúc phản hồi sinh viên tiếng Việt</h1>'
    '<p>Ứng dụng demo so sánh hai mô hình học sâu — BiLSTM huấn luyện từ đầu và PhoBERT tinh chỉnh từ '
    'mô hình ngôn ngữ tiền huấn luyện — trên bộ dữ liệu UIT-VSFC, phân loại mỗi câu phản hồi vào một trong ba nhãn '
    f'{badge("Tiêu cực")} {badge("Trung tính")} {badge("Tích cực")}.</p>'
    '<div class="vs-chips"><span class="vs-chip">Bộ dữ liệu UIT-VSFC</span>'
    '<span class="vs-chip">3 lớp cảm xúc</span><span class="vs-chip">BiLSTM · PhoBERT</span>'
    '<span class="vs-chip">PyTorch</span></div></div>'
)

# Hàng KPI
section("Kết quả trên tập test", "Đọc trực tiếp từ file metrics của từng mô hình.")
cards = []
for m in MODEL_NAMES:
    met = load_metrics(m)
    foot = f"Nguồn: <code>{met['_path']}</code>" if met else f"Chưa có <code>{metrics_path(m)}</code>"
    cards.append(kpi_card(f"{m} · Accuracy", fmt_pct(met["test_acc"]) if met else None, foot, MODEL_COLORS[m]))
    cards.append(kpi_card(f"{m} · Macro-F1", fmt_pct(met["test_macro_f1"]) if met else None, foot, MODEL_COLORS[m]))
kpi_row(cards, 4)

# Bộ dữ liệu và mô hình
section("Bộ dữ liệu và mô hình")
summ = split_summary()
if summ.empty:
    data_card = ('<div class="vs-card"><p class="vs-card-title">Bộ dữ liệu UIT-VSFC</p>'
                 '<p class="vs-card-sub">Không tìm thấy <code>data/processed/*.csv</code>.</p></div>')
else:
    rows = "".join(f"<dt>{r.split}</dt><dd>{fmt_int(r.n)} câu</dd>" for r in summ.itertuples())
    total = summ[LABELS].sum()
    dist = "".join(
        f'<dt><span class="vs-dot" style="background:{LABEL_COLORS[l]};margin-right:8px"></span>{l}</dt>'
        f'<dd>{total[l] / total.sum() * 100:.1f}%</dd>' for l in LABELS)
    data_card = (
        '<div class="vs-card"><p class="vs-card-title">Bộ dữ liệu UIT-VSFC</p>'
        '<p class="vs-card-sub">Vietnamese Students’ Feedback Corpus — phản hồi của sinh viên về giảng viên và môn học, '
        'đã chuẩn hoá và tách từ bằng underthesea.</p>'
        f'<dl class="vs-dl">{rows}<dt>Tổng</dt><dd>{fmt_int(summ.n.sum())} câu</dd></dl>' +
        f'<p class="vs-card-sub" style="margin:16px 0 8px">Tỉ lệ nhãn (cả 3 tập)</p><dl class="vs-dl">{dist}</dl>'
        '<div class="vs-note">Tính từ <code>data/processed/</code>.</div></div>')


def model_card(m):
    ok = has_checkpoint(m)
    status = tag("Có checkpoint", "ok") if ok else tag("Chưa có checkpoint", "miss")
    if m == "BiLSTM":
        cfg = load_json("models/bilstm/config.json") or {}
        desc = "Embedding học từ đầu, 2 tầng LSTM hai chiều, gộp mean + max pooling."
        items = [("Embedding", cfg.get("emb_dim")), ("Hidden", cfg.get("hidden")), ("Số tầng", cfg.get("layers")),
                 ("Từ vựng", cfg.get("vocab_size")), ("Độ dài tối đa", cfg.get("max_len"))]
    else:
        cfg = load_json("models/phobert/train_config.json") or {}
        desc = "Tinh chỉnh vinai/phobert-base (RoBERTa, 12 tầng) với đầu phân loại 3 lớp."
        items = [("Mô hình gốc", cfg.get("base_model")), ("Learning rate", cfg.get("lr")),
                 ("Batch size", cfg.get("batch_size")), ("Số epoch", cfg.get("epochs")), ("Độ dài tối đa", cfg.get("max_len"))]
    met = load_metrics(m)
    if met:
        items.append(("Epoch đã train", met.get("epochs_trained")))
    dl = "".join(f"<dt>{k}</dt><dd>{v if v is not None else '—'}</dd>" for k, v in items)
    return (f'<div class="vs-card" style="border-top:3px solid {MODEL_COLORS[m]}">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:4px">'
            f'<p class="vs-card-title" style="margin:0">{m}</p>{status}</div>'
            f'<p class="vs-card-sub">{desc}</p><dl class="vs-dl">{dl}</dl>'
            f'<div class="vs-note">Checkpoint: <code>{checkpoint_path(m)}</code></div></div>')


html(f'<div class="vs-grid vs-grid-3">{data_card}{model_card("BiLSTM")}{model_card("PhoBERT")}</div>')

# Hướng dẫn
section("Bắt đầu")
html('<div class="vs-grid vs-grid-3">'
     '<div class="vs-card"><p class="vs-card-title">Dự đoán 1 câu</p><p class="vs-card-sub" style="margin:0">'
     'Nhập một phản hồi, chọn mô hình và xem xác suất từng nhãn.</p></div>'
     '<div class="vs-card"><p class="vs-card-title">Dự đoán hàng loạt</p><p class="vs-card-sub" style="margin:0">'
     'Tải file CSV/TXT, chạy mô hình cho toàn bộ và tải kết quả về.</p></div>'
     '<div class="vs-card"><p class="vs-card-title">So sánh mô hình</p><p class="vs-card-sub" style="margin:0">'
     'Báo cáo theo lớp, ma trận nhầm lẫn, đường cong huấn luyện.</p></div></div>')
note("Mọi con số trên trang được đọc từ <code>results/</code> và <code>data/processed/</code>; "
     "ô trống nghĩa là chưa có file tương ứng.")
