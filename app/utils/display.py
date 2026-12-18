"""
Display utilities cho Streamlit UI.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, List, Optional


def display_probability_bar_chart(probabilities: Dict[str, float], title: str, color: str = "#1f77b4") -> None:
    """
    Hiển thị biểu đồ cột xác suất dự đoán.
    """
    df = pd.DataFrame({
        'Label': list(probabilities.keys()),
        'Probability': list(probabilities.values())
    })
    df = df.sort_values('Probability', ascending=True)

    fig = px.bar(
        df,
        x='Probability',
        y='Label',
        orientation='h',
        title=title,
        text='Probability',
        color_discrete_sequence=[color]
    )
    fig.update_traces(texttemplate='%{text:.3f}', textposition='outside')
    fig.update_layout(
        xaxis=dict(range=[0, 1.1], title='Confidence'),
        yaxis=dict(title=''),
        height=250,
        margin=dict(l=10, r=10, t=40, b=10)
    )
    st.plotly_chart(fig, use_container_width=True)


def display_result_card(result: Dict, label_type: str) -> None:
    """
    Hiển thị card kết quả dự đoán (sentiment hoặc topic).
    """
    if result is None:
        st.warning(f"{label_type} head không khả dụng cho model này")
        return

    label = result['label']
    confidence = result['confidence']
    probabilities = result['probabilities']

    # Color mapping
    if label_type == 'sentiment':
        color_map = {
            'Positive': '#28a745',
            'Neutral': '#ffc107',
            'Negative': '#dc3545'
        }
        icon_map = {
            'Positive': '😊',
            'Neutral': '😐',
            'Negative': '😞'
        }
    else:  # topic
        color_map = {
            'Lecturer': '#007bff',
            'Program': '#6f42c1',
            'Facilities': '#20c997',
            'Others': '#6c757d'
        }
        icon_map = {
            'Lecturer': '👨‍🏫',
            'Program': '📚',
            'Facilities': '🏫',
            'Others': '📦'
        }

    color = color_map.get(label, '#1f77b4')
    icon = icon_map.get(label, '')

    # Main result
    st.markdown(f"""
    <div style="
        padding: 1.5rem;
        border-radius: 10px;
        background: linear-gradient(135deg, {color}15, {color}05);
        border-left: 5px solid {color};
        margin-bottom: 1rem;
    ">
        <h3 style="margin: 0; color: {color};">
            {icon} {label}
        </h3>
        <p style="margin: 0.5rem 0 0 0; font-size: 1.2rem; font-weight: 600;">
            Confidence: {confidence:.2%}
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Probability chart
    display_probability_bar_chart(probabilities, f"Phân bố xác suất {label_type}", color)


def display_model_info(info: Dict) -> None:
    """
    Hiển thị thông tin model trong sidebar hoặc expander.
    """
    st.markdown("### 📋 Thông tin Model")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Loại Model", info.get('model_type', 'N/A'))
        st.metric("Tham số", f"{info.get('total_parameters', 0):,}")

    with col2:
        st.metric("Device", info.get('device', 'N/A'))
        st.metric("Trainable", f"{info.get('trainable_parameters', 0):,}")

    if info.get('model_type') == 'BILSTM':
        st.markdown("**Kiến trúc BiLSTM:**")
        st.markdown(f"- Vocab size: {info.get('vocab_size', 'N/A')}")
        st.markdown(f"- Embedding dim: {info.get('embedding_dim', 'N/A')}")
        st.markdown(f"- Hidden size: {info.get('hidden_size', 'N/A')}")
        st.markdown(f"- LSTM layers: {info.get('num_layers', 'N/A')}")
    else:
        st.markdown("**Kiến trúc PhoBERT:**")
        st.markdown(f"- Model: {info.get('model_name', 'N/A')}")
        st.markdown(f"- Pooling: {info.get('pooling_strategy', 'N/A')}")
        st.markdown(f"- Task mode: {info.get('task_mode', 'N/A')}")
        st.markdown(f"- Freeze encoder: {info.get('freeze_encoder', 'N/A')}")


def display_confusion_matrix(cm: List[List[int]], labels: List[str], title: str) -> None:
    """
    Hiển thị confusion matrix heatmap.
    """
    import numpy as np

    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=labels,
        y=labels,
        colorscale='Blues',
        text=cm,
        texttemplate='%{text}',
        textfont={"size": 14},
        showscale=True
    ))
    fig.update_layout(
        title=title,
        xaxis_title='Predicted',
        yaxis_title='Actual',
        height=400,
        margin=dict(l=10, r=10, t=40, b=10)
    )
    st.plotly_chart(fig, use_container_width=True)


def display_metrics_table(metrics: Dict) -> None:
    """
    Hiển thị bảng metrics.
    """
    if not metrics:
        st.info("Chưa có metrics")
        return

    df = pd.DataFrame([metrics])
    st.dataframe(df, use_container_width=True)


def display_training_history(history: Dict) -> None:
    """
    Hiển thị biểu đồ training history (loss, accuracy).
    """
    if not history:
        st.info("Chưa có training history")
        return

    # Create subplots
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Loss', 'Accuracy')
    )

    epochs = list(range(1, len(history.get('train_loss', [])) + 1))

    if 'train_loss' in history:
        fig.add_trace(go.Scatter(x=epochs, y=history['train_loss'], name='Train Loss'), row=1, col=1)
    if 'val_loss' in history:
        fig.add_trace(go.Scatter(x=epochs, y=history['val_loss'], name='Val Loss'), row=1, col=1)

    if 'train_sentiment_acc' in history:
        fig.add_trace(go.Scatter(x=epochs, y=history['train_sentiment_acc'], name='Train Sentiment Acc'), row=1, col=2)
    if 'val_sentiment_acc' in history:
        fig.add_trace(go.Scatter(x=epochs, y=history['val_sentiment_acc'], name='Val Sentiment Acc'), row=1, col=2)
    if 'train_topic_acc' in history:
        fig.add_trace(go.Scatter(x=epochs, y=history['train_topic_acc'], name='Train Topic Acc'), row=1, col=2)
    if 'val_topic_acc' in history:
        fig.add_trace(go.Scatter(x=epochs, y=history['val_topic_acc'], name='Val Topic Acc'), row=1, col=2)

    fig.update_layout(height=400, showlegend=True)
    st.plotly_chart(fig, use_container_width=True)


def show_error_message(error: Exception) -> None:
    """
    Hiển thị thông báo lỗi thân thiện.
    """
    st.error(f"❌ **Lỗi:** {type(error).__name__}: {str(error)}")
    st.info("💡 Gợi ý: Kiểm tra đầu vào hoặc thử lại với câu ngắn hơn.")


def format_prediction_history(history: List[Dict]) -> pd.DataFrame:
    """
    Format prediction history thành DataFrame để hiển thị/export.
    """
    rows = []
    for i, item in enumerate(history):
        row = {
            'STT': i + 1,
            'Input': item.get('input', ''),
            'Sentiment': item.get('sentiment', {}).get('label', 'N/A'),
            'Sentiment Conf': f"{item.get('sentiment', {}).get('confidence', 0):.2%}",
            'Topic': item.get('topic', {}).get('label', 'N/A'),
            'Topic Conf': f"{item.get('topic', {}).get('confidence', 0):.2%}",
            'Model': item.get('model_type', 'N/A')
        }
        rows.append(row)
    return pd.DataFrame(rows)