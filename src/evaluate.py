"""
Evaluation script cho BiLSTM và PhoBERT.
Đánh giá model trên test set, tính metrics, vẽ confusion matrix, lưu kết quả.
"""

import os
import sys
import yaml
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import json
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, Tuple, List, Optional, Any
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report
)
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.datasets import BiLSTMDataset, PhoBERTDataset
from src.collators import create_collate_fn
from src.models.bilstm import BiLSTMModel, create_bilstm_model
from src.models.phobert import PhoBERTModel, create_phobert_model
from src.preprocessing.vn_tokenize import build_vocabulary
from transformers import AutoTokenizer


def load_config(config_path: str) -> dict:
    """Load YAML config file."""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # Convert numeric strings to proper types
    def convert_numeric(obj):
        if isinstance(obj, dict):
            return {k: convert_numeric(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_numeric(v) for v in obj]
        elif isinstance(obj, str):
            # Try to convert to int or float
            try:
                if '.' in obj or 'e' in obj.lower():
                    return float(obj)
                else:
                    return int(obj)
            except ValueError:
                return obj
        else:
            return obj

    return convert_numeric(config)


def load_data(data_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, validation, test DataFrames from CSV files."""
    train_df = pd.read_csv(os.path.join(data_dir, 'train', 'train.csv'))
    val_df = pd.read_csv(os.path.join(data_dir, 'validation', 'validation.csv'))
    test_df = pd.read_csv(os.path.join(data_dir, 'test', 'test.csv'))
    return train_df, val_df, test_df


def build_bilstm_vocab(train_df: pd.DataFrame, min_freq: int = 1) -> dict:
    """Xây dựng vocabulary từ train data cho BiLSTM."""
    train_texts = train_df['sentence'].tolist()
    vocab = build_vocabulary(train_texts, min_freq=min_freq)
    return vocab


def load_phobert_tokenizer(model_name: str = "vinai/phobert-base", use_fast: bool = False):
    """Load PhoBERT tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=use_fast)
    return tokenizer


def create_eval_loader(config: dict, eval_df: pd.DataFrame, train_df: pd.DataFrame = None) -> Tuple[DataLoader, Any, int]:
    """Tạo DataLoader cho evaluation set (validation hoặc test)."""
    model_type = config['model']['model_type']
    batch_size = config['general']['batch_size']
    num_workers = config['hardware'].get('num_workers', 4)
    max_len = config['sequence'].get('max_len', None)

    if model_type == 'bilstm':
        if train_df is None:
            raise ValueError("train_df required for BiLSTM to build vocabulary")
        vocab = build_bilstm_vocab(train_df, min_freq=config['model'].get('min_freq', 1))
        pad_idx = vocab['<PAD>']

        eval_dataset = BiLSTMDataset(eval_df, vocab)
        collate_fn = create_collate_fn('bilstm', pad_idx)
        tokenizer_or_vocab = vocab

    elif model_type == 'phobert':
        tokenizer = load_phobert_tokenizer(
            config['model'].get('model_name', 'vinai/phobert-base'),
            use_fast=config['model'].get('use_fast_tokenizer', False)
        )
        pad_idx = tokenizer.pad_token_id

        eval_dataset = PhoBERTDataset(eval_df, tokenizer)
        collate_fn = create_collate_fn('phobert', pad_idx)
        tokenizer_or_vocab = tokenizer

    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    # Truncation: use a wrapper class instead of monkey-patching
    if max_len is not None:
        class TruncatedDataset:
            def __init__(self, dataset, max_len, model_type):
                self.dataset = dataset
                self.max_len = max_len
                self.model_type = model_type

            def __len__(self):
                return len(self.dataset)

            def __getitem__(self, idx):
                item = self.dataset[idx]
                if self.model_type == 'bilstm':
                    input_ids, sentiment, topic = item
                    if len(input_ids) > self.max_len:
                        input_ids = input_ids[:self.max_len]
                    return input_ids, sentiment, topic
                else:
                    input_ids, attention_mask, sentiment, topic = item
                    if len(input_ids) > self.max_len:
                        input_ids = input_ids[:self.max_len]
                        attention_mask = attention_mask[:self.max_len]
                    return input_ids, attention_mask, sentiment, topic

        eval_dataset = TruncatedDataset(eval_dataset, max_len, model_type)

    eval_loader = DataLoader(
        eval_dataset, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=num_workers, pin_memory=True
    )

    return eval_loader, tokenizer_or_vocab, pad_idx


def create_model(config: dict, vocab_size: int = None) -> nn.Module:
    """Tạo model từ config."""
    model_type = config['model']['model_type']
    model_config = config['model']

    if model_type == 'bilstm':
        if vocab_size is None:
            vocab_size = model_config.get('vocab_size', 10000)
        model_config['vocab_size'] = vocab_size
        model = create_bilstm_model(model_config)
    elif model_type == 'phobert':
        model = create_phobert_model(model_config)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    return model


def load_checkpoint(checkpoint_path: str, model: nn.Module, device: torch.device = None) -> Dict:
    """Load checkpoint."""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    return checkpoint


def evaluate(model: nn.Module, test_loader: DataLoader, device: torch.device,
             config: dict) -> Dict:
    """Đánh giá model trên test set."""
    model.eval()

    model_type = config['model']['model_type']
    task_mode = config['model'].get('task_mode', 'multitask')
    sentiment_weight = config['loss'].get('sentiment_weight', 1.0)
    topic_weight = config['loss'].get('topic_weight', 1.0)

    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_sentiment_loss = 0.0
    total_topic_loss = 0.0
    num_batches = 0

    # Predictions và ground truth
    sentiment_preds = []
    sentiment_trues = []
    topic_preds = []
    topic_trues = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            if model_type == 'bilstm':
                input_ids, attention_mask, sentiment_labels, topic_labels = batch
            else:
                input_ids, attention_mask, sentiment_labels, topic_labels = batch

            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            sentiment_labels = sentiment_labels.to(device)
            topic_labels = topic_labels.to(device)

            sentiment_logits, topic_logits = model(input_ids, attention_mask)

            # Compute loss based on task_mode
            if task_mode == 'multitask':
                if sentiment_logits is None or topic_logits is None:
                    raise RuntimeError(f"task_mode='multitask' nhưng model trả về None logits. "
                                       f"sentiment_logits={sentiment_logits is None}, topic_logits={topic_logits is None}")
                sentiment_loss = criterion(sentiment_logits, sentiment_labels)
                topic_loss = criterion(topic_logits, topic_labels)
                loss = sentiment_weight * sentiment_loss + topic_weight * topic_loss
            elif task_mode == 'sentiment':
                if sentiment_logits is None:
                    raise RuntimeError(f"task_mode='sentiment' nhưng sentiment_logits là None.")
                sentiment_loss = criterion(sentiment_logits, sentiment_labels)
                loss = sentiment_weight * sentiment_loss
                topic_loss = torch.tensor(0.0, device=device)
            elif task_mode == 'topic':
                if topic_logits is None:
                    raise RuntimeError(f"task_mode='topic' nhưng topic_logits là None.")
                topic_loss = criterion(topic_logits, topic_labels)
                loss = topic_weight * topic_loss
                sentiment_loss = torch.tensor(0.0, device=device)
            else:
                raise ValueError(f"Unknown task_mode: {task_mode}")

            total_loss += loss.item()
            total_sentiment_loss += sentiment_loss.item() if isinstance(sentiment_loss, torch.Tensor) else sentiment_loss
            total_topic_loss += topic_loss.item() if isinstance(topic_loss, torch.Tensor) else topic_loss
            num_batches += 1

            # Collect predictions only for active tasks
            if task_mode in ['multitask', 'sentiment']:
                if sentiment_logits is not None:
                    sentiment_preds.extend(sentiment_logits.argmax(dim=1).cpu().numpy())
                    sentiment_trues.extend(sentiment_labels.cpu().numpy())
            if task_mode in ['multitask', 'topic']:
                if topic_logits is not None:
                    topic_preds.extend(topic_logits.argmax(dim=1).cpu().numpy())
                    topic_trues.extend(topic_labels.cpu().numpy())

    # Convert to numpy arrays
    sentiment_preds = np.array(sentiment_preds) if sentiment_preds else np.array([])
    sentiment_trues = np.array(sentiment_trues) if sentiment_trues else np.array([])
    topic_preds = np.array(topic_preds) if topic_preds else np.array([])
    topic_trues = np.array(topic_trues) if topic_trues else np.array([])

    # Metrics
    SENTIMENT_LABELS = [0, 1, 2]
    TOPIC_LABELS = [0, 1, 2, 3]

    # Only compute metrics for active tasks
    if task_mode in ['multitask', 'sentiment']:
        sentiment_acc = accuracy_score(sentiment_trues, sentiment_preds)
        sentiment_precision, sentiment_recall, sentiment_f1, _ = precision_recall_fscore_support(
            sentiment_trues, sentiment_preds, average='macro', zero_division=0, labels=SENTIMENT_LABELS
        )
        sentiment_per_class = precision_recall_fscore_support(
            sentiment_trues, sentiment_preds, average=None, zero_division=0, labels=SENTIMENT_LABELS
        )
        sentiment_cm = confusion_matrix(sentiment_trues, sentiment_preds, labels=SENTIMENT_LABELS)
    else:
        sentiment_acc = 0.0
        sentiment_precision = sentiment_recall = sentiment_f1 = 0.0
        sentiment_per_class = (np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3, dtype=int))
        sentiment_cm = np.zeros((3, 3), dtype=int)

    if task_mode in ['multitask', 'topic']:
        topic_acc = accuracy_score(topic_trues, topic_preds)
        topic_precision, topic_recall, topic_f1, _ = precision_recall_fscore_support(
            topic_trues, topic_preds, average='macro', zero_division=0, labels=TOPIC_LABELS
        )
        topic_per_class = precision_recall_fscore_support(
            topic_trues, topic_preds, average=None, zero_division=0, labels=TOPIC_LABELS
        )
        topic_cm = confusion_matrix(topic_trues, topic_preds, labels=TOPIC_LABELS)
    else:
        topic_acc = 0.0
        topic_precision = topic_recall = topic_f1 = 0.0
        topic_per_class = (np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4, dtype=int))
        topic_cm = np.zeros((4, 4), dtype=int)

    return {
        'loss': total_loss / num_batches,
        'sentiment_loss': total_sentiment_loss / num_batches,
        'topic_loss': total_topic_loss / num_batches,
        'sentiment_accuracy': sentiment_acc,
        'topic_accuracy': topic_acc,
        'sentiment_macro_f1': sentiment_f1,
        'topic_macro_f1': topic_f1,
        'sentiment_macro_precision': sentiment_precision,
        'sentiment_macro_recall': sentiment_recall,
        'topic_macro_precision': topic_precision,
        'topic_macro_recall': topic_recall,
        'sentiment_per_class': {
            'precision': sentiment_per_class[0].tolist(),
            'recall': sentiment_per_class[1].tolist(),
            'f1': sentiment_per_class[2].tolist(),
            'support': sentiment_per_class[3].tolist()
        },
        'topic_per_class': {
            'precision': topic_per_class[0].tolist(),
            'recall': topic_per_class[1].tolist(),
            'f1': topic_per_class[2].tolist(),
            'support': topic_per_class[3].tolist()
        },
        'sentiment_confusion_matrix': sentiment_cm.tolist(),
        'topic_confusion_matrix': topic_cm.tolist(),
        'sentiment_predictions': sentiment_preds.tolist(),
        'sentiment_ground_truth': sentiment_trues.tolist(),
        'topic_predictions': topic_preds.tolist(),
        'topic_ground_truth': topic_trues.tolist()
    }


def plot_confusion_matrix(cm: np.ndarray, class_names: List[str], title: str, save_path: str):
    """Vẽ và lưu confusion matrix."""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_training_history(history: Dict, save_path: str):
    """Vẽ training history (loss, accuracy)."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    epochs = range(1, len(history['train_loss']) + 1)

    # Loss
    axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    axes[0, 0].plot(epochs, history['val_loss'], 'r-', label='Val Loss')
    axes[0, 0].set_title('Total Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    # Sentiment Loss
    axes[0, 1].plot(epochs, history['train_sentiment_loss'], 'b-', label='Train Sentiment Loss')
    axes[0, 1].plot(epochs, history['val_sentiment_loss'], 'r-', label='Val Sentiment Loss')
    axes[0, 1].set_title('Sentiment Loss')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    # Topic Loss
    axes[1, 0].plot(epochs, history['train_topic_loss'], 'b-', label='Train Topic Loss')
    axes[1, 0].plot(epochs, history['val_topic_loss'], 'r-', label='Val Topic Loss')
    axes[1, 0].set_title('Topic Loss')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    # Accuracy
    axes[1, 1].plot(epochs, history['val_sentiment_acc'], 'g-', label='Val Sentiment Acc')
    axes[1, 1].plot(epochs, history['val_topic_acc'], 'm-', label='Val Topic Acc')
    axes[1, 1].set_title('Validation Accuracy')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy')
    axes[1, 1].legend()
    axes[1, 1].grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def save_results(results: Dict, config: dict, checkpoint_info: Dict,
                 results_dir: str, exp_name: str):
    """Lưu kết quả evaluation."""
    results_path = Path(results_dir)
    figures_dir = results_path / 'figures'
    tables_dir = results_path / 'tables'
    logs_dir = results_path / 'logs'

    for d in [figures_dir, tables_dir, logs_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Save metrics JSON
    metrics_path = tables_dir / f'{exp_name}_test_metrics.json'

    def convert(obj):
        if isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert(v) for v in obj]
        return obj

    metrics = convert(results)
    metrics['checkpoint_info'] = checkpoint_info
    metrics['config'] = config

    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    # Save classification reports
    task_mode = config['model'].get('task_mode', 'multitask')

    if task_mode in ['multitask', 'sentiment']:
        sentiment_report = classification_report(
            results['sentiment_ground_truth'],
            results['sentiment_predictions'],
            target_names=['Negative', 'Neutral', 'Positive'],
            output_dict=True
        )
    else:
        sentiment_report = {}

    if task_mode in ['multitask', 'topic']:
        topic_report = classification_report(
            results['topic_ground_truth'],
            results['topic_predictions'],
            target_names=['Lecturer', 'Training Program', 'Facilities', 'Others'],
            output_dict=True
        )
    else:
        topic_report = {}

    report_path = tables_dir / f'{exp_name}_classification_reports.json'
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump({
            'sentiment': convert(sentiment_report),
            'topic': convert(topic_report)
        }, f, indent=2, ensure_ascii=False)

    # Plot confusion matrices
    sentiment_cm = np.array(results['sentiment_confusion_matrix'])
    topic_cm = np.array(results['topic_confusion_matrix'])

    plot_confusion_matrix(
        sentiment_cm, ['Negative', 'Neutral', 'Positive'],
        'Sentiment Confusion Matrix',
        str(figures_dir / f'{exp_name}_sentiment_cm.png')
    )

    if task_mode in ['multitask', 'topic']:
        plot_confusion_matrix(
            topic_cm, ['Lecturer', 'Training Program', 'Facilities', 'Others'],
            'Topic Confusion Matrix',
            str(figures_dir / f'{exp_name}_topic_cm.png')
        )

    # Plot training history if available
    history_path = logs_dir / f'{exp_name}_history.json'
    if history_path.exists():
        with open(history_path, 'r') as f:
            history = json.load(f)
        plot_training_history(history, str(figures_dir / f'{exp_name}_training_history.png'))

    print(f"Results saved to: {results_dir}")
    print(f"  Metrics: {metrics_path}")
    print(f"  Reports: {report_path}")
    print(f"  Figures: {figures_dir}")


def evaluate_model(config_path: str, checkpoint_path: str = None):
    """Main evaluation function."""
    # Load config
    config = load_config(config_path)

    # Device
    device = torch.device(config['hardware'].get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"Using device: {device}")

    # Load data
    data_dir = config['general'].get('data_dir', 'data')
    train_df, val_df, test_df = load_data(data_dir)
    print(f"Data loaded: test={len(test_df)}")

    # Create test loader
    test_loader, tokenizer_or_vocab, pad_idx = create_eval_loader(config, test_df, train_df)
    print(f"Test loader created. Batches: {len(test_loader)}")

    # Create model
    vocab_size = len(tokenizer_or_vocab) if config['model']['model_type'] == 'bilstm' else None
    model = create_model(config, vocab_size).to(device)
    print(f"Model created. Parameters: {model.get_num_parameters()}")

    # Load checkpoint
    if checkpoint_path is None:
        # Try to find best checkpoint
        model_type = config['model']['model_type']
        results_dir = config['general'].get('results_dir', 'results')
        checkpoint_path = Path(results_dir) / 'checkpoints' / model_type / f'{model_type}_best.pt'

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = load_checkpoint(str(checkpoint_path), model, device)
    print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}, "
          f"best_val_loss={checkpoint.get('best_val_loss', 'unknown'):.4f}")

    # Evaluate
    print("Starting evaluation...")
    results = evaluate(model, test_loader, device, config)

    # Print results
    print("\n" + "=" * 60)
    print("TEST RESULTS")
    print("=" * 60)
    print(f"Test Loss: {results['loss']:.4f}")
    print(f"  Sentiment Loss: {results['sentiment_loss']:.4f}")
    print(f"  Topic Loss: {results['topic_loss']:.4f}")
    print(f"Sentiment Accuracy: {results['sentiment_accuracy']:.4f}")
    print(f"  Macro F1: {results['sentiment_macro_f1']:.4f}")
    print(f"  Macro Precision: {results['sentiment_macro_precision']:.4f}")
    print(f"  Macro Recall: {results['sentiment_macro_recall']:.4f}")
    print(f"Topic Accuracy: {results['topic_accuracy']:.4f}")
    print(f"  Macro F1: {results['topic_macro_f1']:.4f}")
    print(f"  Macro Precision: {results['topic_macro_precision']:.4f}")
    print(f"  Macro Recall: {results['topic_macro_recall']:.4f}")

    print("\nSentiment Per-Class F1:")
    for i, (f1, support) in enumerate(zip(results['sentiment_per_class']['f1'],
                                           results['sentiment_per_class']['support'])):
        class_names = ['Negative', 'Neutral', 'Positive']
        print(f"  {class_names[i]}: F1={f1:.4f} (support={support})")

    print("\nTopic Per-Class F1:")
    for i, (f1, support) in enumerate(zip(results['topic_per_class']['f1'],
                                           results['topic_per_class']['support'])):
        class_names = ['Facilities', 'Training Program', 'Lecturer', 'Others']
        print(f"  {class_names[i]}: F1={f1:.4f} (support={support})")

    # Save results
    exp_name = config['general'].get('exp_name', f"{config['model']['model_type']}_eval")
    results_dir = config['general'].get('results_dir', 'results')

    checkpoint_info = {
        'epoch': checkpoint.get('epoch'),
        'best_val_loss': checkpoint.get('best_val_loss'),
        'checkpoint_path': str(checkpoint_path)
    }

    save_results(results, config, checkpoint_info, results_dir, exp_name)

    return results


def evaluate_validation_model(config_path: str, checkpoint_path: str = None) -> Dict:
    """
    Đánh giá model trên validation set (cho Ablation Study).

    Args:
        config_path: Đường dẫn file config YAML
        checkpoint_path: Đường dẫn checkpoint (optional, tự tìm best nếu None)

    Returns:
        Dict chứa metrics trên validation set
    """
    # Load config
    config = load_config(config_path)

    # Device
    device = torch.device(config['hardware'].get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"Using device: {device}")

    # Load data
    data_dir = config['general'].get('data_dir', 'data')
    train_df, val_df, test_df = load_data(data_dir)
    print(f"Data loaded: validation={len(val_df)}")

    # Create validation loader
    val_loader, tokenizer_or_vocab, pad_idx = create_eval_loader(config, val_df, train_df)
    print(f"Validation loader created. Batches: {len(val_loader)}")

    # Create model
    vocab_size = len(tokenizer_or_vocab) if config['model']['model_type'] == 'bilstm' else None
    model = create_model(config, vocab_size).to(device)
    print(f"Model created. Parameters: {model.get_num_parameters()}")

    # Load checkpoint
    task_mode = config['model'].get('task_mode', 'multitask')

    if checkpoint_path is None:
        model_type = config['model']['model_type']
        results_dir = Path(config['general'].get('results_dir', 'results'))

        checkpoint_dir = results_dir / 'checkpoints' / model_type

        if task_mode != 'multitask':
            checkpoint_dir = checkpoint_dir / task_mode

        checkpoint_path = checkpoint_dir / f'{model_type}_best.pt'
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = load_checkpoint(str(checkpoint_path), model, device)
    print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}, "
          f"best_val_loss={checkpoint.get('best_val_loss', 'unknown'):.4f}")

    # Evaluate on validation set
    print("Starting validation evaluation...")
    results = evaluate(model, val_loader, device, config)

    # Print results
    print("\n" + "=" * 60)
    print("VALIDATION RESULTS (Ablation)")
    print("=" * 60)
    print(f"Val Loss: {results['loss']:.4f}")
    print(f"  Sentiment Loss: {results['sentiment_loss']:.4f}")
    print(f"  Topic Loss: {results['topic_loss']:.4f}")
    print(f"Sentiment Accuracy: {results['sentiment_accuracy']:.4f}")
    print(f"  Macro F1: {results['sentiment_macro_f1']:.4f}")
    print(f"  Macro Precision: {results['sentiment_macro_precision']:.4f}")
    print(f"  Macro Recall: {results['sentiment_macro_recall']:.4f}")
    print(f"Topic Accuracy: {results['topic_accuracy']:.4f}")
    print(f"  Macro F1: {results['topic_macro_f1']:.4f}")
    print(f"  Macro Precision: {results['topic_macro_precision']:.4f}")
    print(f"  Macro Recall: {results['topic_macro_recall']:.4f}")

    # Lấy tên thí nghiệm
    exp_name = config['general'].get(
        'exp_name',
        f"{config['model']['model_type']}_{task_mode}"
    )

    # Tạo thư mục lưu kết quả
    results_dir = Path(config['general'].get('results_dir', 'results'))
    tables_dir = results_dir / 'tables'
    tables_dir.mkdir(parents=True, exist_ok=True)

    # Loại bỏ predictions và ground truth khỏi file metrics
    excluded_keys = {
        'sentiment_predictions',
        'sentiment_ground_truth',
        'topic_predictions',
        'topic_ground_truth'
    }

    metrics = {
        key: value
        for key, value in results.items()
        if key not in excluded_keys
    }

    # Gom metrics và thông tin checkpoint
    validation_results = {
        'experiment': exp_name,
        'model_type': config['model']['model_type'],
        'task_mode': task_mode,
        'checkpoint': {
            'path': str(checkpoint_path),
            'epoch': checkpoint.get('epoch'),
            'best_val_loss': checkpoint.get('best_val_loss')
        },
        'validation_samples': len(val_df),
        'metrics': metrics
    }

    # Lưu JSON
    output_path = tables_dir / f'{exp_name}_validation_metrics.json'

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(
            validation_results,
            f,
            ensure_ascii=False,
            indent=4
        )

    print(f"\nValidation metrics saved: {output_path}")

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate BiLSTM or PhoBERT"
    )

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to config YAML file"
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint file (optional)"
    )

    parser.add_argument(
        "--split",
        type=str,
        choices=["validation", "test"],
        default="test",
        help="Dataset split for evaluation"
    )

    args = parser.parse_args()

    if args.split == "validation":
        evaluate_validation_model(args.config, args.checkpoint)
    else:
        evaluate_model(args.config, args.checkpoint)