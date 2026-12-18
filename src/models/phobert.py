"""
PhoBERT Model cho Multi-task Learning (Sentiment + Topic).
Kiến trúc:
Input IDs + Attention Mask -> PhoBERT Base Encoder -> Shared Representation ->
                                                              -> Sentiment Head (3 classes)
                                                              -> Topic Head (4 classes)
"""

import torch
import torch.nn as nn
from typing import Tuple, Dict, Optional
from transformers import AutoModel, AutoConfig


class PhoBERTModel(nn.Module):
    """
    PhoBERT (vinai/phobert-base) với 2 classification heads cho sentiment (3 classes) và topic (4 classes).
    """

    def __init__(self,
                 model_name: str = "vinai/phobert-base",
                 num_sentiment_classes: int = 3,
                 num_topic_classes: int = 4,
                 dropout: float = 0.1,
                 pooling_strategy: str = "cls",
                 freeze_encoder: bool = False,
                 task_mode: str = "multitask"):
        """
        Args:
            model_name: Tên model PhoBERT pretrained (mặc định "vinai/phobert-base")
            num_sentiment_classes: Số classes cho sentiment (mặc định 3)
            num_topic_classes: Số classes cho topic (mặc định 4)
            dropout: Dropout rate trước classification heads
            pooling_strategy: Cách lấy representation từ encoder ('cls', 'mean', 'max')
            freeze_encoder: Có đóng băng encoder pretrained hay không (mặc định False - fine-tune)
            task_mode: Chế độ task ('multitask', 'sentiment', 'topic')
        """
        super().__init__()

        self.model_name = model_name
        self.num_sentiment_classes = num_sentiment_classes
        self.num_topic_classes = num_topic_classes
        self.dropout = dropout
        self.pooling_strategy = pooling_strategy
        self.freeze_encoder = freeze_encoder
        self.task_mode = task_mode

        # Validate task_mode
        if task_mode not in ["multitask", "sentiment", "topic"]:
            raise ValueError(f"task_mode must be 'multitask', 'sentiment', or 'topic', got '{task_mode}'")

        # Load PhoBERT config và model
        self.config = AutoConfig.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)

        # Hidden size từ PhoBERT config (768 cho phobert-base)
        self.hidden_size = self.config.hidden_size

        # Đóng băng encoder nếu yêu cầu
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

        # Dropout layer
        self.dropout_layer = nn.Dropout(dropout)

        # Classification heads - chỉ khởi tạo theo task_mode
        self.sentiment_head = None
        self.topic_head = None

        if task_mode in ["multitask", "sentiment"]:
            self.sentiment_head = nn.Sequential(
                nn.Linear(self.hidden_size, self.hidden_size // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(self.hidden_size // 2, num_sentiment_classes)
            )

        if task_mode in ["multitask", "topic"]:
            self.topic_head = nn.Sequential(
                nn.Linear(self.hidden_size, self.hidden_size // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(self.hidden_size // 2, num_topic_classes)
            )

        # Khởi tạo trọng số cho heads
        self._init_heads()

    def _init_heads(self):
        """Khởi tạo trọng số cho classification heads."""
        for module in [self.sentiment_head, self.topic_head]:
            if module is not None:
                for layer in module:
                    if isinstance(layer, nn.Linear):
                        nn.init.xavier_uniform_(layer.weight)
                        if layer.bias is not None:
                            nn.init.zeros_(layer.bias)

    def _pool_output(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Pooling strategy để lấy shared representation từ encoder output.

        Args:
            last_hidden_state: (batch_size, seq_len, hidden_size)
            attention_mask: (batch_size, seq_len)

        Returns:
            pooled: (batch_size, hidden_size)
        """
        if self.pooling_strategy == "cls":
            # Lấy token [CLS] (token đầu tiên)
            return last_hidden_state[:, 0]

        elif self.pooling_strategy == "mean":
            # Mean pooling với attention mask
            mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
            sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            return sum_embeddings / sum_mask

        elif self.pooling_strategy == "max":
            # Max pooling với attention mask
            mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
            # Set padding positions to large negative value
            masked_hidden = last_hidden_state * mask_expanded + (1 - mask_expanded) * -1e9
            return torch.max(masked_hidden, dim=1)[0]

        else:
            raise ValueError(f"Unknown pooling_strategy: {self.pooling_strategy}. Must be 'cls', 'mean', or 'max'")

    def forward(self,
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Forward pass.

        Args:
            input_ids: (batch_size, seq_len) - token IDs từ PhoBERT tokenizer
            attention_mask: (batch_size, seq_len) - 1 cho token thực, 0 cho padding

        Returns:
            sentiment_logits: (batch_size, num_sentiment_classes) hoặc None
            topic_logits: (batch_size, num_topic_classes) hoặc None
        """
        # PhoBERT encoder
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )

        # last_hidden_state: (batch_size, seq_len, hidden_size)
        last_hidden_state = outputs.last_hidden_state

        # Pooling để lấy shared representation
        shared_repr = self._pool_output(last_hidden_state, attention_mask)

        # Dropout
        shared_repr = self.dropout_layer(shared_repr)

        # Classification heads
        sentiment_logits = self.sentiment_head(shared_repr) if self.sentiment_head is not None else None
        topic_logits = self.topic_head(shared_repr) if self.topic_head is not None else None

        return sentiment_logits, topic_logits

    def get_shared_representation(self,
                                  input_ids: torch.Tensor,
                                  attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Lấy shared representation từ encoder (không qua classification heads).

        Returns:
            shared_repr: (batch_size, hidden_size)
        """
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        last_hidden_state = outputs.last_hidden_state
        shared_repr = self._pool_output(last_hidden_state, attention_mask)
        return shared_repr

    def get_num_parameters(self) -> Dict[str, int]:
        """Trả về số lượng parameters."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        encoder_params = sum(p.numel() for p in self.encoder.parameters())
        head_params = total - encoder_params

        return {
            'total': total,
            'trainable': trainable,
            'encoder': encoder_params,
            'heads': head_params
        }

    def set_encoder_trainable(self, trainable: bool):
        """Bật/tắt training cho encoder (dùng cho gradual unfreezing)."""
        for param in self.encoder.parameters():
            param.requires_grad = trainable


def create_phobert_model(config: dict) -> PhoBERTModel:
    """
    Factory function tạo PhoBERT model từ config.

    Args:
        config: Dict chứa các hyperparameters

    Returns:
        PhoBERTModel instance
    """
    return PhoBERTModel(
        model_name=config.get('model_name', 'vinai/phobert-base'),
        num_sentiment_classes=config.get('num_sentiment_classes', 3),
        num_topic_classes=config.get('num_topic_classes', 4),
        dropout=config.get('dropout', 0.1),
        pooling_strategy=config.get('pooling_strategy', 'cls'),
        freeze_encoder=config.get('freeze_encoder', False),
        task_mode=config.get('task_mode', 'multitask')
    )