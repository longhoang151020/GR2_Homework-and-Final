"""
Collate functions cho BiLSTM và PhoBERT.
Gom nhiều sample có độ dài khác nhau thành một batch tensor.
Dynamic padding theo batch tiết kiệm bộ nhớ hơn padding toàn bộ dataset.
"""

import torch
from torch.nn.utils.rnn import pad_sequence
from typing import List, Tuple


def bilstm_collate_fn(batch: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
                      pad_idx: int = 0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Collate function cho BiLSTM.
    
    Args:
        batch: List of (input_ids, sentiment, topic) từ BiLSTMDataset
        pad_idx: Index của <PAD> token (mặc định 0)
    
    Returns:
        padded_input_ids: (batch_size, max_seq_len)
        attention_mask: (batch_size, max_seq_len) - 1 cho token thực, 0 cho padding
        sentiment_batch: (batch_size,)
        topic_batch: (batch_size,)
    """
    input_ids_list = [item[0] for item in batch]
    sentiment_list = [item[1] for item in batch]
    topic_list = [item[2] for item in batch]
    
    # Pad input_ids theo chiều dài tối đa trong batch
    # batch_first=True: output shape (batch_size, max_seq_len)
    padded_input_ids = pad_sequence(input_ids_list, batch_first=True, padding_value=pad_idx)
    
    # Tạo attention_mask: 1 cho token thực, 0 cho padding
    attention_mask = (padded_input_ids != pad_idx).long()
    
    # Stack labels
    sentiment_batch = torch.stack(sentiment_list)
    topic_batch = torch.stack(topic_list)
    
    return padded_input_ids, attention_mask, sentiment_batch, topic_batch


def phobert_collate_fn(batch: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
                       pad_idx: int = 1) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Collate function cho PhoBERT.
    
    Args:
        batch: List of (input_ids, attention_mask, sentiment, topic) từ PhoBERTDataset
        pad_idx: pad_token_id của PhoBERT tokenizer (mặc định 1 cho vinai/phobert-base)
    
    Returns:
        padded_input_ids: (batch_size, max_seq_len)
        padded_attention_mask: (batch_size, max_seq_len)
        sentiment_batch: (batch_size,)
        topic_batch: (batch_size,)
    """
    input_ids_list = [item[0] for item in batch]
    attention_mask_list = [item[1] for item in batch]
    sentiment_list = [item[2] for item in batch]
    topic_list = [item[3] for item in batch]
    
    # Pad input_ids
    padded_input_ids = pad_sequence(input_ids_list, batch_first=True, padding_value=pad_idx)
    
    # Pad attention_mask (padding_value=0 cho attention mask)
    padded_attention_mask = pad_sequence(attention_mask_list, batch_first=True, padding_value=0)
    
    # Stack labels
    sentiment_batch = torch.stack(sentiment_list)
    topic_batch = torch.stack(topic_list)
    
    return padded_input_ids, padded_attention_mask, sentiment_batch, topic_batch


def create_collate_fn(model_type: str, pad_idx: int = None):
    """
    Factory function tạo collate function phù hợp.
    
    Args:
        model_type: 'bilstm' hoặc 'phobert'
        pad_idx: Padding index (nếu None, dùng mặc định: 0 cho BiLSTM, 1 cho PhoBERT)
    
    Returns:
        Collate function
    """
    if model_type == 'bilstm':
        if pad_idx is None:
            pad_idx = 0
        return lambda batch: bilstm_collate_fn(batch, pad_idx)
    elif model_type == 'phobert':
        if pad_idx is None:
            pad_idx = 1  # vinai/phobert-base pad_token_id = 1
        return lambda batch: phobert_collate_fn(batch, pad_idx)
    else:
        raise ValueError(f"Unknown model_type: {model_type}. Must be 'bilstm' or 'phobert'")