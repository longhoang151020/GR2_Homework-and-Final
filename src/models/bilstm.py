"""
BiLSTM Model cho Multi-task Learning (Sentiment + Topic).
Kiến trúc:
Input IDs -> Embedding -> BiLSTM -> Shared Representation -> 
                                          -> Sentiment Head (3 classes)
                                          -> Topic Head (4 classes)
"""

import torch
import torch.nn as nn
from typing import Tuple, Dict, Optional


class BiLSTMModel(nn.Module):
    """
    BiLSTM với 2 classification heads cho sentiment (3 classes) và topic (4 classes).
    """
    
    def __init__(self,
                 vocab_size: int,
                 embedding_dim: int = 256,
                 hidden_size: int = 256,
                 num_layers: int = 2,
                 dropout: float = 0.3,
                 num_sentiment_classes: int = 3,
                 num_topic_classes: int = 4,
                 pad_idx: int = 0,
                 bidirectional: bool = True):
        """
        Args:
            vocab_size: Kích thước vocabulary (bao gồm <PAD> và <UNK>)
            embedding_dim: Kích thước embedding vector
            hidden_size: Kích thước hidden state của LSTM
            num_layers: Số lớp LSTM
            dropout: Dropout rate giữa các lớp LSTM và trước classification heads
            num_sentiment_classes: Số classes cho sentiment (mặc định 3)
            num_topic_classes: Số classes cho topic (mặc định 4)
            pad_idx: Index của padding token (mặc định 0)
            bidirectional: Có sử dụng BiLSTM hay không (mặc định True)
        """
        super().__init__()
        
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.num_sentiment_classes = num_sentiment_classes
        self.num_topic_classes = num_topic_classes
        self.pad_idx = pad_idx
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        
        # Embedding layer
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_idx
        )
        
        # BiLSTM layer
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # Dropout sau LSTM
        self.dropout_layer = nn.Dropout(dropout)
        
        # Shared representation size
        shared_size = hidden_size * self.num_directions
        
        # Classification heads
        self.sentiment_head = nn.Sequential(
            nn.Linear(shared_size, shared_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(shared_size // 2, num_sentiment_classes)
        )
        
        self.topic_head = nn.Sequential(
            nn.Linear(shared_size, shared_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(shared_size // 2, num_topic_classes)
        )
        
        # Khởi tạo trọng số
        self._init_weights()
    
    def _init_weights(self):
        """Khởi tạo trọng số cho embedding và linear layers."""
        # Embedding initialization
        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)
        # Đảm bảo padding embedding = 0
        with torch.no_grad():
            self.embedding.weight[self.pad_idx].fill_(0)
        
        # Linear layers initialization
        for module in [self.sentiment_head, self.topic_head]:
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)
    
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            input_ids: (batch_size, seq_len) - token IDs
            attention_mask: (batch_size, seq_len) - 1 cho token thực, 0 cho padding
        
        Returns:
            sentiment_logits: (batch_size, num_sentiment_classes)
            topic_logits: (batch_size, num_topic_classes)
        """
        batch_size, seq_len = input_ids.shape
        
        # Embedding
        embedded = self.embedding(input_ids)  # (batch_size, seq_len, embedding_dim)
        
        # BiLSTM
        # packed sequence nếu có attention_mask để tối ưu
        if attention_mask is not None:
            # Tính độ dài thực của mỗi sequence
            lengths = attention_mask.sum(dim=1).cpu()
            # Pack sequence
            packed_embedded = nn.utils.rnn.pack_padded_sequence(
                embedded, lengths, batch_first=True, enforce_sorted=False
            )
            packed_output, (hidden, cell) = self.lstm(packed_embedded)
            # Unpack
            output, _ = nn.utils.rnn.pad_packed_sequence(packed_output, batch_first=True)
        else:
            output, (hidden, cell) = self.lstm(embedded)
        
        # Lấy representation cuối cùng (last hidden state)
        # hidden shape: (num_layers * num_directions, batch_size, hidden_size)
        # Lấy hidden state của layer cuối cùng
        if self.bidirectional:
            # Concatenate forward và backward hidden states của layer cuối
            hidden_forward = hidden[-2]  # Forward direction của layer cuối
            hidden_backward = hidden[-1]  # Backward direction của layer cuối
            shared_repr = torch.cat([hidden_forward, hidden_backward], dim=1)
        else:
            shared_repr = hidden[-1]  # (batch_size, hidden_size)
        
        # Dropout
        shared_repr = self.dropout_layer(shared_repr)
        
        # Classification heads
        sentiment_logits = self.sentiment_head(shared_repr)
        topic_logits = self.topic_head(shared_repr)
        
        return sentiment_logits, topic_logits
    
    def get_shared_representation(self, input_ids: torch.Tensor, attention_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Lấy shared representation (để dùng cho feature extraction hoặc transfer learning).
        
        Returns:
            shared_repr: (batch_size, hidden_size * num_directions)
        """
        batch_size, seq_len = input_ids.shape
        
        embedded = self.embedding(input_ids)
        
        if attention_mask is not None:
            lengths = attention_mask.sum(dim=1).cpu()
            packed_embedded = nn.utils.rnn.pack_padded_sequence(
                embedded, lengths, batch_first=True, enforce_sorted=False
            )
            packed_output, (hidden, cell) = self.lstm(packed_embedded)
        else:
            output, (hidden, cell) = self.lstm(embedded)
        
        if self.bidirectional:
            hidden_forward = hidden[-2]
            hidden_backward = hidden[-1]
            shared_repr = torch.cat([hidden_forward, hidden_backward], dim=1)
        else:
            shared_repr = hidden[-1]
        
        return shared_repr
    
    def get_num_parameters(self) -> Dict[str, int]:
        """Trả về số lượng parameters."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        embedding_params = sum(p.numel() for p in self.embedding.parameters())
        lstm_params = sum(p.numel() for p in self.lstm.parameters())
        head_params = total - embedding_params - lstm_params
        
        return {
            'total': total,
            'trainable': trainable,
            'embedding': embedding_params,
            'lstm': lstm_params,
            'heads': head_params
        }


def create_bilstm_model(config: dict) -> BiLSTMModel:
    """
    Factory function tạo BiLSTM model từ config.
    
    Args:
        config: Dict chứa các hyperparameters
        
    Returns:
        BiLSTMModel instance
    """
    return BiLSTMModel(
        vocab_size=config.get('vocab_size', 10000),
        embedding_dim=config.get('embedding_dim', 256),
        hidden_size=config.get('hidden_size', 256),
        num_layers=config.get('num_layers', 2),
        dropout=config.get('dropout', 0.3),
        num_sentiment_classes=config.get('num_sentiment_classes', 3),
        num_topic_classes=config.get('num_topic_classes', 4),
        pad_idx=config.get('pad_idx', 0),
        bidirectional=config.get('bidirectional', True)
    )