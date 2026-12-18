"""
Prediction component cho Streamlit UI.
Chứa logic giao diện dự đoán đơn lẻ.
"""

import streamlit as st
from typing import Dict, Optional
import time


def render_prediction_page(engine, model_type: str) -> None:
    """
    Render trang dự đoán chính.

    Args:
        engine: InferenceEngine instance
        model_type: 'bilstm' hoặc 'phobert'
    """
    st.markdown("## 🔮 Dự đoán Phân loại Phản hồi")

    # Input area
    st.markdown("### 📝 Nhập phản hồi sinh viên")

    # Example texts
    examples = {
        "Ví dụ Positive - Lecturer": "Tôi rất hài lòng với chất lượng giảng dạy của giảng viên, nhiệt tình và dễ hiểu.",
        "Ví dụ Negative - Lecturer": "Giảng viên dạy rất kém, không hiểu bài giảng, không hỗ trợ sinh viên.",
        "Ví dụ Negative - Program": "Chương trình đào tạo cũ kỹ, không cập nhật công nghệ mới.",
        "Ví dụ Positive - Facilities": "Cơ sở vật chất tốt, thư viện rộng rãi, máy tính hiện đại.",
        "Ví dụ Neutral - Others": "Món ăn ở food court bình thường, giá hơi cao."
    }

    col1, col2 = st.columns([3, 1])
    with col2:
        example_choice = st.selectbox(
            "Ví dụ nhanh:",
            ["Tự nhập"] + list(examples.keys()),
            key="example_select"
        )

    default_text = examples.get(example_choice, "") if example_choice != "Tự nhập" else ""

    # Text input
    input_text = st.text_area(
        "Nội dung phản hồi:",
        value=default_text,
        height=120,
        placeholder="Nhập phản hồi tiếng Việt tại đây...",
        key="input_text",
        help="Hỗ trợ tiếng Việt, tự động chuẩn hóa và phân đoạn từ"
    )

    # Character count
    char_count = len(input_text.strip())
    if char_count > 0:
        st.caption(f"📏 {char_count} ký tự")

    # Predict button
    predict_disabled = char_count == 0

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        predict_button = st.button(
            "🚀 Dự đoán",
            type="primary",
            use_container_width=True,
            disabled=predict_disabled,
            key="predict_button"
        )

    # Results area
    if predict_button:
        if not input_text.strip():
            st.warning("⚠️ Vui lòng nhập nội dung phản hồi.")
            return

        # Show spinner and predict
        with st.spinner("Đang dự đoán..."):
            start_time = time.time()
            try:
                result = engine.predict(input_text.strip())
                elapsed = time.time() - start_time
                st.success(f"✅ Hoàn tất trong {elapsed:.2f}s")

                # Display results
                st.markdown("---")
                st.markdown("### 📊 Kết quả dự đoán")

                col1, col2 = st.columns(2)
                with col1:
                    from app.utils.display import display_result_card
                    display_result_card(result['sentiment'], 'sentiment')

                with col2:
                    display_result_card(result['topic'], 'topic')

                # Save to history
                if 'prediction_history' not in st.session_state:
                    st.session_state.prediction_history = []

                st.session_state.prediction_history.insert(0, {
                    'input': input_text.strip(),
                    'sentiment': result['sentiment'],
                    'topic': result['topic'],
                    'model_type': model_type.upper(),
                    'elapsed': elapsed
                })

                # Keep only last 20 predictions
                st.session_state.prediction_history = st.session_state.prediction_history[:20]

            except Exception as e:
                from app.utils.display import show_error_message
                show_error_message(e)

    # Prediction History
    if st.session_state.get('prediction_history'):
        st.markdown("---")
        with st.expander("📜 Lịch sử dự đoán (phiên này)", expanded=False):
            history = st.session_state.prediction_history
            for i, item in enumerate(history):
                col1, col2, col3, col4 = st.columns([3, 2, 2, 1])
                with col1:
                    st.caption(f"**{item['input'][:60]}{'...' if len(item['input']) > 60 else ''}**")
                with col2:
                    st.caption(f"Sentiment: {item['sentiment']['label']} ({item['sentiment']['confidence']:.1%})")
                with col3:
                    st.caption(f"Topic: {item['topic']['label']} ({item['topic']['confidence']:.1%})")
                with col4:
                    st.caption(f"{item['model_type']}")

            if st.button("🗑️ Xóa lịch sử", key="clear_history"):
                st.session_state.prediction_history = []
                st.rerun()


def render_sidebar_controls() -> Dict:
    """
    Render sidebar controls cho model selection và settings.
    Returns dict with selected options.
    """
    with st.sidebar:
        st.markdown("## ⚙️ Cài đặt Model")

        # Model selection
        model_type = st.selectbox(
            "Chọn Model:",
            ["BiLSTM", "PhoBERT"],
            index=0,
            help="BiLSTM: Nhanh, chạy tốt trên CPU. PhoBERT: Chính xác hơn, cần GPU."
        )

        st.markdown("---")

        # Device info
        import torch
        device = "CUDA" if torch.cuda.is_available() else "CPU"
        st.markdown(f"**Device:** {device}")
        if torch.cuda.is_available():
            st.markdown(f"**GPU:** {torch.cuda.get_device_name(0)}")
            st.markdown(f"**VRAM:** {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

        st.markdown("---")

        # Model info expander
        with st.expander("ℹ️ Thông tin Model", expanded=False):
            st.markdown("""
            **BiLSTM Multi-task:**
            - Vocab: 4,011 tokens (từ train set)
            - Embedding: 256 dim
            - Hidden: 256, 2 layers
            - Params: ~3.9M

            **PhoBERT Multi-task:**
            - Base: vinai/phobert-base
            - Hidden: 768 dim
            - Pooling: CLS token
            - Params: ~135M
            """)

        return {
            'model_type': model_type.lower(),
            'device': device.lower()
        }


def render_page_config() -> None:
    """
    Cấu hình trang Streamlit.
    """
    st.set_page_config(
        page_title="UIT-VSFC Classification Demo",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded",
        menu_items={
            'Get Help': None,
            'Report a bug': None,
            'About': """
            # UIT-VSFC Vietnamese Student Feedback Classification
            
            Demo phân loại Sentiment và Topic cho phản hồi sinh viên tiếng Việt.
            
            **Models:** BiLSTM & PhoBERT Multi-task Learning
            **Dataset:** UIT-VSFC (Vietnamese Student Feedback Corpus)
            """
        }
    )

    # Custom CSS
    st.markdown("""
    <style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: 700;
    }
    .sub-header {
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
    }
    .stTextArea > div > div > textarea {
        border-radius: 8px;
    }
    </style>
    """, unsafe_allow_html=True)