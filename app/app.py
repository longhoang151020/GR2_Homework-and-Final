"""
UIT-VSFC Vietnamese Student Feedback Classification - Streamlit Demo

Chạy: streamlit run app/app.py
"""

import streamlit as st
import torch
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.inference import create_inference_engine
from app.components.prediction import render_page_config, render_sidebar_controls, render_prediction_page


def load_engine(model_type: str, device: str):
    """
    Load InferenceEngine.
    Không sử dụng @st.cache_resource để chỉ giữ 1 model trong bộ nhớ tại một thời điểm,
    tránh occupy RAM/VRAM bởi cả hai model cùng lúc.
    """
    try:
        engine = create_inference_engine(
            model_type=model_type,
            device=device
        )
        return engine
    except Exception as e:
        st.error(f"Không thể nạp model {model_type}: {e}")
        return None


def main():
    # Page config
    render_page_config()

    # Header
    st.markdown('<h1 class="main-header">🎓 UIT-VSFC Classification</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Phân loại Sentiment và Topic cho Phản hồi Sinh viên Tiếng Việt</p>', unsafe_allow_html=True)

    # Sidebar controls
    settings = render_sidebar_controls()
    model_type = settings['model_type']
    device = settings['device']

    # Load engine, chỉ giữ 1 model trong session_state tại một thời điểm
    if 'engine' not in st.session_state or st.session_state.get('engine_model_type') != model_type:
        # Thay thế model cũ (bị garbage collected), không giữ cả hai model
        st.session_state.engine = load_engine(model_type, device)
        st.session_state.engine_model_type = model_type
        st.session_state.engine_device = device
    engine = st.session_state.engine

    if engine is None:
        st.stop()

    # Model info in sidebar
    with st.sidebar:
        st.markdown("---")
        with st.expander("📋 Chi tiết Model", expanded=True):
            from app.utils.display import display_model_info
            display_model_info(engine.get_model_info())

    # Main content tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "🔮 Dự đoán",
        "📦 Dự đoán hàng loạt",
        "📊 Đánh giá Model",
        "ℹ️ Giới thiệu"
    ])

    with tab1:
        render_prediction_page(engine, model_type)

    with tab2:
        render_batch_prediction_page(engine, model_type)

    with tab3:
        render_evaluation_page(engine, model_type)

    with tab4:
        render_about_page()


def render_batch_prediction_page(engine, model_type: str) -> None:
    """Trang dự đoán hàng loạt từ CSV."""
    st.markdown("## 📦 Dự đoán hàng loạt (Batch Prediction)")

    st.markdown("""
    Tải lên file CSV chứa cột `sentence` để dự đoán nhiều phản hồi cùng lúc.
    File kết quả sẽ chứa thêm cột `sentiment`, `sentiment_confidence`, `topic`, `topic_confidence`.
    """)

    uploaded_file = st.file_uploader(
        "Chọn file CSV:",
        type=['csv'],
        help="CSV phải có cột 'sentence'. Các cột khác sẽ bị bỏ qua."
    )

    if uploaded_file is not None:
        import pandas as pd

        try:
            df = pd.read_csv(uploaded_file)

            if 'sentence' not in df.columns:
                st.error("❌ File CSV phải có cột 'sentence'")
                return

            st.info(f"📄 Đã tải: {len(df)} dòng, cột: {list(df.columns)}")

            # Preview
            with st.expander("👀 Xem trước dữ liệu (5 dòng đầu)", expanded=True):
                st.dataframe(df.head())

            if st.button("🚀 Chạy dự đoán hàng loạt", type="primary", use_container_width=True):
                progress_bar = st.progress(0)
                status_text = st.empty()

                results = []
                texts = df['sentence'].astype(str).tolist()

                for i, text in enumerate(texts):
                    try:
                        result = engine.predict(text)
                        results.append({
                            'sentence': text,
                            'sentiment': result['sentiment']['label'],
                            'sentiment_confidence': result['sentiment']['confidence'],
                            'topic': result['topic']['label'],
                            'topic_confidence': result['topic']['confidence']
                        })
                    except Exception as e:
                        results.append({
                            'sentence': text,
                            'sentiment': 'ERROR',
                            'sentiment_confidence': 0.0,
                            'topic': 'ERROR',
                            'topic_confidence': 0.0
                        })

                    progress_bar.progress((i + 1) / len(texts))
                    status_text.text(f"Đang xử lý: {i + 1}/{len(texts)}")

                result_df = pd.DataFrame(results)
                status_text.text("✅ Hoàn tất!")

                # Show results
                st.markdown("### 📊 Kết quả")
                st.dataframe(result_df)

                # Download button
                csv = result_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    "💾 Tải kết quả (CSV)",
                    data=csv,
                    file_name=f"predictions_{model_type}.csv",
                    mime="text/csv",
                    use_container_width=True
                )

                # Summary stats
                st.markdown("### 📈 Thống kê")
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**Phân bố Sentiment:**")
                    sentiment_counts = result_df['sentiment'].value_counts()
                    st.bar_chart(sentiment_counts)
                with col2:
                    st.markdown("**Phân bố Topic:**")
                    topic_counts = result_df['topic'].value_counts()
                    st.bar_chart(topic_counts)

        except Exception as e:
            st.error(f"❌ Lỗi đọc file: {e}")


def render_evaluation_page(engine, model_type: str) -> None:
    """Trang hiển thị metrics và confusion matrix từ training logs."""
    st.markdown("## 📊 Đánh giá Model (Từ Training Logs)")

    import json
    from pathlib import Path

    # Load metrics from results
    results_dir = PROJECT_ROOT / 'results'

    if model_type == 'bilstm':
        tables_dir = results_dir / 'tables'
        figures_dir = results_dir / 'figures'
    else:
        tables_dir = results_dir / 'tables'
        figures_dir = results_dir / 'figures'

    # Try to load test metrics
    test_metrics_file = tables_dir / f'{model_type}_multitask_test_metrics.json'
    val_metrics_file = tables_dir / f'{model_type}_multitask_validation_metrics.json'
    class_report_file = tables_dir / f'{model_type}_multitask_classification_reports.json'

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📈 Test Metrics")
        if test_metrics_file.exists():
            with open(test_metrics_file, 'r') as f:
                test_metrics = json.load(f)
            from app.utils.display import display_metrics_table
            display_metrics_table(test_metrics)
        else:
            st.info(f"Chưa có file: {test_metrics_file.name}")

    with col2:
        st.markdown("### 📈 Validation Metrics")
        if val_metrics_file.exists():
            with open(val_metrics_file, 'r') as f:
                val_metrics = json.load(f)
            display_metrics_table(val_metrics)
        else:
            st.info(f"Chưa có file: {val_metrics_file.name}")

    # Classification Reports
    st.markdown("### 📋 Classification Reports")
    if class_report_file.exists():
        with open(class_report_file, 'r') as f:
            class_reports = json.load(f)

        tab_sent, tab_topic = st.tabs(["Sentiment", "Topic"])
        with tab_sent:
            if 'sentiment' in class_reports:
                import pandas as pd
                df = pd.DataFrame(class_reports['sentiment']).T
                st.dataframe(df.style.format("{:.4f}"))
        with tab_topic:
            if 'topic' in class_reports:
                import pandas as pd
                df = pd.DataFrame(class_reports['topic']).T
                st.dataframe(df.style.format("{:.4f}"))
    else:
        st.info(f"Chưa có file: {class_report_file.name}")

    # Confusion Matrix Images
    st.markdown("### 🔥 Confusion Matrix")
    col1, col2 = st.columns(2)

    sentiment_cm = figures_dir / f'{model_type}_multitask_sentiment_cm.png'
    topic_cm = figures_dir / f'{model_type}_multitask_topic_cm.png'

    with col1:
        if sentiment_cm.exists():
            st.image(str(sentiment_cm), caption="Sentiment Confusion Matrix", use_container_width=True)
        else:
            st.info(f"Chưa có: {sentiment_cm.name}")

    with col2:
        if topic_cm.exists():
            st.image(str(topic_cm), caption="Topic Confusion Matrix", use_container_width=True)
        else:
            st.info(f"Chưa có: {topic_cm.name}")

    # Training History
    st.markdown("### 📉 Training History")
    history_img = figures_dir / f'{model_type}_multitask_training_history.png'
    if history_img.exists():
        st.image(str(history_img), caption="Training History (Loss & Accuracy)", use_container_width=True)
    else:
        st.info(f"Chưa có: {history_img.name}")


def render_about_page() -> None:
    """Trang giới thiệu dự án."""
    st.markdown("## ℹ️ Giới thiệu Dự án")

    st.markdown("""
    ### 🎯 Mục tiêu
    Xây dựng hệ thống phân loại tự động phản hồi sinh viên tiếng Việt (UIT-VSFC) thành:
    - **Sentiment:** Negative (0), Neutral (1), Positive (2)
    - **Topic:** Lecturer (0), Program (1), Facilities (2), Others (3)

    ### 📊 Dataset: UIT-VSFC
    - **Nguồn:** UIT-VSFC (Vietnamese Student Feedback Corpus)
    - **Train:** 11,426 samples
    - **Validation:** ~1,500 samples
    - **Test:** ~3,000 samples

    **Phân bố Sentiment:**
    - Negative: 5,325 (46.6%)
    - Neutral: 458 (4.0%)
    - Positive: 5,643 (49.4%)

    **Phân bố Topic:**
    - Lecturer: 8,166 (71.5%)
    - Program: 2,201 (19.3%)
    - Facilities: 497 (4.4%)
    - Others: 562 (4.9%)

    ### 🏗️ Kiến trúc Model

    #### BiLSTM Multi-task
    ```
    Input IDs → Embedding(256) → BiLSTM(256×2 layers) → Shared Repr(512)
                                                        ↓
                                    ┌──────────────────┴──────────────────┐
                                    ↓                                     ↓
                            Sentiment Head(3)                     Topic Head(4)
    ```
    - Vocabulary: 4,011 tokens (xây dựng từ train set, min_freq=1)
    - Parameters: ~3.9M
    - Chạy tốt trên CPU

    #### PhoBERT Multi-task
    ```
    Input IDs + Mask → PhoBERT Base (vinai/phobert-base) → CLS Pooling(768)
                                                                        ↓
                                        ┌─────────────────────┴─────────────────────┐
                                        ↓                                             ↓
                                Sentiment Head(3)                              Topic Head(4)
    ```
    - Pretrained: vinai/phobert-base (64K vocab)
    - Parameters: ~135M (fine-tune full encoder)
    - Cần GPU (RTX 3050 4GB VRAM với batch_size=8, grad_accum=2)

    ### ⚙️ Preprocessing Pipeline
    1. **Clean text:** Chuẩn hóa whitespace
    2. **Word Segmentation:** underthesea.word_tokenize (tách từ ghép bằng `_`)
    3. **Tokenization:**
       - BiLSTM: Map token → ID qua vocabulary
       - PhoBERT: Segment → join → HF tokenizer (add_special_tokens=True)

    ### 📁 Cấu trúc Artifacts
    ```
    artifacts/
    └── bilstm/
        └── vocab.pkl          # Vocabulary BiLSTM (4,011 tokens)

    results/checkpoints/
    ├── bilstm/
    │   ├── bilstm_best.pt     # 47 MB
    │   └── bilstm_latest.pt
    └── phobert/
        ├── phobert_best.pt    # 1.6 GB
        └── phobert_latest.pt
    ```

    ### 🚀 Chạy Local
    ```bash
    # Cài đặt dependencies
    pip install -r requirements.txt

    # Chạy Streamlit
    streamlit run app/app.py
    ```

    ### ⚠️ Giới hạn
    - Dataset lệch class (Lecturer 71.5%, Neutral 4%)
    - BiLSTM vocabulary chỉ chứa từ trong train set → OOV rate cao trên domain mới
    - PhoBERT tokenizer fixed (vinai/phobert-base) → phụ thuộc pretrained tokenizer
    - Chỉ hỗ trợ tiếng Việt
    - Không xử lý được ngữ cảnh hội thoại nhiều câu

    ### 📜 License & Credits
    - Dataset: UIT-VSFC (NLP Lab, UIT)
    - PhoBERT: VinAI Research
    - underthesea: Vietnamese NLP toolkit
    """)


if __name__ == '__main__':
    main()