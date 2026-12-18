"""
Inference Engine cho BiLSTM và PhoBERT.
Chỉ chịu trách nhiệm nạp model, preprocessing, và dự đoán.
Không chứa logic training hay giao diện Streamlit.
"""

import torch
import torch.nn.functional as F
import yaml
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Union, Tuple
import logging

from src.models.bilstm import create_bilstm_model
from src.models.phobert import create_phobert_model
from src.preprocessing.vn_tokenize import segment_text, tokenize_bilstm, tokenize_phobert
from src.preprocessing.clean import clean_text
from transformers import AutoTokenizer

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Label mappings
SENTIMENT_LABELS = ["Negative", "Neutral", "Positive"]
TOPIC_LABELS = ["Lecturer", "Program", "Facilities", "Others"]

# Sentiment: 0=Negative, 1=Neutral, 2=Positive
# Topic: 0=Lecturer, 1=Program, 2=Facilities, 3=Others


class InferenceEngine:
    """
    Unified inference interface cho BiLSTM và PhoBERT.
    """

    def __init__(
        self,
        model_type: str,
        checkpoint_path: str,
        config_path: str,
        vocab_path: Optional[str] = None,
        device: Optional[str] = None
    ):
        """
        Khởi tạo inference engine.

        Args:
            model_type: 'bilstm' hoặc 'phobert'
            checkpoint_path: Đường dẫn đến .pt checkpoint
            config_path: Đường dẫn đến YAML config
            vocab_path: Đường dẫn đến vocab.pkl (chỉ cần cho BiLSTM)
            device: 'cuda', 'cpu', hoặc None (tự động)
        """
        self.model_type = model_type.lower()
        self.checkpoint_path = checkpoint_path
        self.config_path = config_path
        self.vocab_path = vocab_path

        # Device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        logger.info(f"Using device: {self.device}")

        # Load config
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        # Load artifacts
        self._load_artifacts()

        # Load model
        self._load_model()

        # Set to eval mode
        self.model.eval()

    def _load_artifacts(self):
        """Nạp vocabulary (BiLSTM) hoặc tokenizer (PhoBERT)."""
        if self.model_type == 'bilstm':
            if self.vocab_path is None:
                raise ValueError("vocab_path is required for BiLSTM")
            with open(self.vocab_path, 'rb') as f:
                self.vocab = pickle.load(f)
            self.pad_idx = self.vocab['<PAD>']
            self.unk_idx = self.vocab['<UNK>']
            logger.info(f"Loaded BiLSTM vocabulary: {len(self.vocab)} tokens")

        elif self.model_type == 'phobert':
            model_name = self.config['model'].get('model_name', 'vinai/phobert-base')
            use_fast = self.config['model'].get('use_fast_tokenizer', False)
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=use_fast)
            logger.info(f"Loaded PhoBERT tokenizer: {model_name} (use_fast={use_fast})")

        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")

    def _load_model(self):
        """Tạo model và nạp checkpoint."""
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)

        if self.model_type == 'bilstm':
            # Lấy vocab_size thực từ checkpoint
            vocab_size = checkpoint['model_state_dict']['embedding.weight'].shape[0]
            self.config['model']['vocab_size'] = vocab_size
            self.model = create_bilstm_model(self.config['model'])
        elif self.model_type == 'phobert':
            self.model = create_phobert_model(self.config['model'])

        # Load state dict
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)

        logger.info(f"Loaded {self.model_type.upper()} from {self.checkpoint_path}")
        logger.info(f"Model params: {sum(p.numel() for p in self.model.parameters()):,}")

    def _preprocess_text(self, text: str) -> str:
        """Chuẩn hóa văn bản đầu vào."""
        return clean_text(text)

    def _tokenize_bilstm(self, text: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """Tokenize cho BiLSTM."""
        text = self._preprocess_text(text)
        token_ids = tokenize_bilstm(text, self.vocab)

        # Truncation theo max_len từ config (mặc định 128)
        max_len = self.config['sequence'].get('max_len', 128)
        if max_len is not None and len(token_ids) > max_len:
            token_ids = token_ids[:max_len]

        input_ids = torch.tensor(token_ids, dtype=torch.long).unsqueeze(0)  # (1, seq_len)
        attention_mask = (input_ids != self.pad_idx).long()
        return input_ids.to(self.device), attention_mask.to(self.device)

    def _tokenize_phobert(self, text: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """Tokenize cho PhoBERT."""
        text = self._preprocess_text(text)
        tokens = segment_text(text)
        segmented_text = " ".join(tokens)

        max_len = self.config['sequence'].get('max_len', 256)

        encoded = self.tokenizer(
            segmented_text,
            add_special_tokens=True,
            return_tensors='pt',
            max_length=max_len,
            truncation=True
        )

        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)
        return input_ids, attention_mask

    def _tokenize(self, text: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """Tokenize theo model type."""
        if self.model_type == 'bilstm':
            return self._tokenize_bilstm(text)
        else:
            return self._tokenize_phobert(text)

    def predict(self, text: str) -> Dict:
        """
        Dự đoán sentiment và topic cho một câu.

        Returns:
            Dict với cấu trúc:
            {
                "sentiment": {
                    "label": "Positive",
                    "confidence": 0.95,
                    "probabilities": {"Negative": 0.01, "Neutral": 0.04, "Positive": 0.95}
                },
                "topic": {
                    "label": "Lecturer",
                    "confidence": 0.91,
                    "probabilities": {"Lecturer": 0.91, "Program": 0.04, "Facilities": 0.03, "Others": 0.02}
                }
            }
        """
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty")

        with torch.inference_mode():
            input_ids, attention_mask = self._tokenize(text)

            # Forward pass
            sentiment_logits, topic_logits = self.model(input_ids, attention_mask)

            result = {}

            # Sentiment prediction
            if sentiment_logits is not None:
                sentiment_probs = F.softmax(sentiment_logits, dim=-1).cpu().numpy()[0]
                sentiment_idx = sentiment_probs.argmax()
                result['sentiment'] = {
                    'label': SENTIMENT_LABELS[sentiment_idx],
                    'confidence': float(sentiment_probs[sentiment_idx]),
                    'probabilities': {
                        label: float(prob) for label, prob in zip(SENTIMENT_LABELS, sentiment_probs)
                    }
                }
            else:
                result['sentiment'] = None

            # Topic prediction
            if topic_logits is not None:
                topic_probs = F.softmax(topic_logits, dim=-1).cpu().numpy()[0]
                topic_idx = topic_probs.argmax()
                result['topic'] = {
                    'label': TOPIC_LABELS[topic_idx],
                    'confidence': float(topic_probs[topic_idx]),
                    'probabilities': {
                        label: float(prob) for label, prob in zip(TOPIC_LABELS, topic_probs)
                    }
                }
            else:
                result['topic'] = None

        return result

    def predict_batch(self, texts: List[str]) -> List[Dict]:
        """Dự đoán cho nhiều câu (chạy tuần tự để đơn giản)."""
        return [self.predict(text) for text in texts]

    def get_model_info(self) -> Dict:
        """Trả về thông tin model."""
        n_params = sum(p.numel() for p in self.model.parameters())
        n_trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        info = {
            'model_type': self.model_type.upper(),
            'checkpoint': self.checkpoint_path,
            'config': self.config_path,
            'device': str(self.device),
            'total_parameters': n_params,
            'trainable_parameters': n_trainable,
        }

        if self.model_type == 'bilstm':
            info['vocab_size'] = len(self.vocab)
            info['embedding_dim'] = self.config['model'].get('embedding_dim')
            info['hidden_size'] = self.config['model'].get('hidden_size')
            info['num_layers'] = self.config['model'].get('num_layers')
        else:
            info['model_name'] = self.config['model'].get('model_name')
            info['pooling_strategy'] = self.config['model'].get('pooling_strategy')
            info['task_mode'] = self.config['model'].get('task_mode')
            info['freeze_encoder'] = self.config['model'].get('freeze_encoder')

        return info


def create_inference_engine(
    model_type: str,
    checkpoint_path: Optional[str] = None,
    config_path: Optional[str] = None,
    vocab_path: Optional[str] = None,
    device: Optional[str] = None
) -> InferenceEngine:
    """
    Factory function tạo InferenceEngine.

    Args:
        model_type: 'bilstm' hoặc 'phobert'
        checkpoint_path: Override checkpoint path (optional)
        config_path: Override config path (optional)
        vocab_path: Override vocab path (BiLSTM only)
        device: Override device (optional)

    Returns:
        InferenceEngine instance
    """
    base_dir = Path(__file__).parent.parent

    # Default paths
    if model_type == 'bilstm':
        checkpoint_path = checkpoint_path or str(base_dir / 'results/checkpoints/bilstm/bilstm_best.pt')
        config_path = config_path or str(base_dir / 'configs/bilstm.yaml')
        vocab_path = vocab_path or str(base_dir / 'artifacts/bilstm/vocab.pkl')
    elif model_type == 'phobert':
        checkpoint_path = checkpoint_path or str(base_dir / 'results/checkpoints/phobert/phobert_best.pt')
        config_path = config_path or str(base_dir / 'configs/phobert.yaml')
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    return InferenceEngine(
        model_type=model_type,
        checkpoint_path=checkpoint_path,
        config_path=config_path,
        vocab_path=vocab_path,
        device=device
    )


# Convenience functions for Streamlit caching
@torch.no_grad()
def predict_single(text: str, model_type: str) -> Dict:
    """
    Convenience function cho Streamlit - tạo engine và predict.
    Không cache engine - dùng cho test nhanh.
    """
    engine = create_inference_engine(model_type)
    return engine.predict(text)


if __name__ == '__main__':
    # Quick test
    import sys

    model_type = sys.argv[1] if len(sys.argv) > 1 else 'bilstm'
    test_text = "Tôi rất hài lòng với chất lượng giảng dạy của giảng viên."

    print(f"Testing {model_type.upper()} inference...")
    engine = create_inference_engine(model_type)

    print(f"\nModel Info:")
    for k, v in engine.get_model_info().items():
        print(f"  {k}: {v}")

    print(f"\nInput: {test_text}")
    result = engine.predict(test_text)

    print(f"\nResult:")
    import json
    print(json.dumps(result, ensure_ascii=False, indent=2))