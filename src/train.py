"""
Training Pipeline cho BiLSTM và PhoBERT Multi-task Learning.
Điều phối toàn bộ quá trình training: load config, data, model, train, validate, save checkpoint.
"""

import os
import sys
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from transformers import AutoTokenizer
from pathlib import Path
from typing import Dict, Tuple, Optional, Any
from datetime import datetime
import json
import numpy as np
import pandas as pd
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.datasets import BiLSTMDataset, PhoBERTDataset
from src.collators import create_collate_fn
from src.models.bilstm import BiLSTMModel, create_bilstm_model
from src.models.phobert import PhoBERTModel, create_phobert_model
from src.preprocessing.vn_tokenize import build_vocabulary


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


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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


def create_dataloaders(config: dict, train_df: pd.DataFrame, val_df: pd.DataFrame,
                       test_df: pd.DataFrame) -> Tuple[DataLoader, DataLoader, DataLoader, Any, Any]:
    """Tạo DataLoaders cho train, validation, test."""
    model_type = config['model']['model_type']
    batch_size = config['general']['batch_size']
    num_workers = config['hardware'].get('num_workers', 4)
    max_len = config['sequence'].get('max_len', None)

    if model_type == 'bilstm':
        # BiLSTM: build vocabulary
        vocab = build_bilstm_vocab(train_df, min_freq=config['model'].get('min_freq', 1))
        pad_idx = vocab['<PAD>']

        train_dataset = BiLSTMDataset(train_df, vocab)
        val_dataset = BiLSTMDataset(val_df, vocab)
        test_dataset = BiLSTMDataset(test_df, vocab)

        collate_fn = create_collate_fn('bilstm', pad_idx)
        tokenizer_or_vocab = vocab

    elif model_type == 'phobert':
        # PhoBERT: load tokenizer
        tokenizer = load_phobert_tokenizer(
            config['model'].get('model_name', 'vinai/phobert-base'),
            use_fast=config['model'].get('use_fast_tokenizer', False)
        )
        pad_idx = tokenizer.pad_token_id

        train_dataset = PhoBERTDataset(train_df, tokenizer)
        val_dataset = PhoBERTDataset(val_df, tokenizer)
        test_dataset = PhoBERTDataset(test_df, tokenizer)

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

        train_dataset = TruncatedDataset(train_dataset, max_len, model_type)
        val_dataset = TruncatedDataset(val_dataset, max_len, model_type)
        test_dataset = TruncatedDataset(test_dataset, max_len, model_type)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=num_workers, pin_memory=True
    )

    return train_loader, val_loader, test_loader, tokenizer_or_vocab, pad_idx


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


def create_optimizer(model: nn.Module, config: dict) -> torch.optim.Optimizer:
    """Tạo optimizer từ config."""
    optimizer_config = config['optimizer']
    lr = float(optimizer_config.get('learning_rate', 1e-3))
    weight_decay = float(optimizer_config.get('weight_decay', 1e-4))

    # Tách parameter groups cho PhoBERT (encoder vs heads)
    if hasattr(model, 'encoder'):
        # PhoBERT: learning rate khác cho encoder và heads
        encoder_lr = float(optimizer_config.get('encoder_learning_rate', lr * 0.1))
        head_lr = float(optimizer_config.get('head_learning_rate', lr))

        encoder_params = []
        head_params = []

        for name, param in model.named_parameters():
            if 'encoder' in name:
                encoder_params.append(param)
            else:
                head_params.append(param)

        param_groups = [
            {'params': encoder_params, 'lr': encoder_lr, 'weight_decay': weight_decay},
            {'params': head_params, 'lr': head_lr, 'weight_decay': weight_decay}
        ]

        optimizer = AdamW(param_groups)
    else:
        # BiLSTM: single learning rate
        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    return optimizer


def create_scheduler(optimizer: torch.optim.Optimizer, config: dict):
    """Tạo learning rate scheduler."""
    scheduler_config = config['training'].get('scheduler', {})
    if not scheduler_config.get('enabled', True):
        return None

    # Ensure all numeric values are floats
    factor = float(scheduler_config.get('factor', 0.5))
    patience = int(scheduler_config.get('patience', 3))
    min_lr = float(scheduler_config.get('min_lr', 1e-6))

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=factor,
        patience=patience,
        min_lr=min_lr
    )
    return scheduler


def compute_loss(sentiment_logits: torch.Tensor, topic_logits: torch.Tensor,
                 sentiment_labels: torch.Tensor, topic_labels: torch.Tensor,
                 sentiment_weight: float = 1.0, topic_weight: float = 1.0,
                 task_mode: str = "multitask") -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Tính loss cho multi-task hoặc single-task learning.

    Args:
        sentiment_logits: Logits cho sentiment (có thể None nếu task_mode != 'sentiment')
        topic_logits: Logits cho topic (có thể None nếu task_mode != 'topic')
        sentiment_labels: Labels cho sentiment
        topic_labels: Labels cho topic
        sentiment_weight: Trọng số loss sentiment
        topic_weight: Trọng số loss topic
        task_mode: 'multitask', 'sentiment', hoặc 'topic'

    Returns:
        total_loss, sentiment_loss, topic_loss
        - Nếu task_mode='sentiment': topic_loss = 0.0
        - Nếu task_mode='topic': sentiment_loss = 0.0
        - Nếu task_mode='multitask': cả hai loss được tính
    """
    device = sentiment_labels.device
    criterion = nn.CrossEntropyLoss()

    # Initialize losses as scalar tensors on correct device
    sentiment_loss = torch.tensor(0.0, device=device)
    topic_loss = torch.tensor(0.0, device=device)

    if task_mode in ["multitask", "sentiment"]:
        if sentiment_logits is None:
            raise RuntimeError(f"task_mode='{task_mode}' nhưng sentiment_logits là None. "
                               f"Kiểm tra model.forward() và config task_mode.")
        sentiment_loss = criterion(sentiment_logits, sentiment_labels)

    if task_mode in ["multitask", "topic"]:
        if topic_logits is None:
            raise RuntimeError(f"task_mode='{task_mode}' nhưng topic_logits là None. "
                               f"Kiểm tra model.forward() và config task_mode.")
        topic_loss = criterion(topic_logits, topic_labels)

    total_loss = sentiment_weight * sentiment_loss + topic_weight * topic_loss

    return total_loss, sentiment_loss, topic_loss


def train_one_epoch(model: nn.Module, train_loader: DataLoader, optimizer: torch.optim.Optimizer,
                    device: torch.device, config: dict, epoch: int) -> Dict[str, float]:
    """Train một epoch."""
    model.train()

    sentiment_weight = config['loss'].get('sentiment_weight', 1.0)
    topic_weight = config['loss'].get('topic_weight', 1.0)
    model_type = config['model']['model_type']
    task_mode = config["model"].get("task_mode", "multitask")

    # Gradient clipping
    max_grad_norm = config['training'].get('max_grad_norm', 1.0)

    # Mixed precision setup
    use_amp = config['hardware'].get('mixed_precision', False) and device.type == 'cuda'
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    # Gradient accumulation
    grad_accum_steps = config['training'].get('gradient_accumulation_steps', 1)

    total_loss = 0.0
    total_sentiment_loss = 0.0
    total_topic_loss = 0.0
    num_batches = 0

    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch} [Train]")

    for i, batch in enumerate(progress_bar):
        if model_type == 'bilstm':
            input_ids, attention_mask, sentiment_labels, topic_labels = batch
        else:
            input_ids, attention_mask, sentiment_labels, topic_labels = batch

        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        sentiment_labels = sentiment_labels.to(device)
        topic_labels = topic_labels.to(device)

        # Mixed precision forward pass
        with torch.cuda.amp.autocast(enabled=use_amp):
            sentiment_logits, topic_logits = model(input_ids, attention_mask)

            loss, sentiment_loss, topic_loss = compute_loss(
                sentiment_logits, topic_logits,
                sentiment_labels, topic_labels,
                sentiment_weight, topic_weight,
                task_mode
            )

            # Scale loss for gradient accumulation
            loss = loss / grad_accum_steps

        # Mixed precision backward pass
        if use_amp:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        # Gradient clipping and optimizer step (with accumulation)
        if (i + 1) % grad_accum_steps == 0:
            if use_amp:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()

            optimizer.zero_grad()

        total_loss += loss.item() * grad_accum_steps
        total_sentiment_loss += sentiment_loss.item()
        total_topic_loss += topic_loss.item()
        num_batches += 1

        progress_bar.set_postfix({
            'loss': f"{loss.item() * grad_accum_steps:.4f}",
            'sent': f"{sentiment_loss.item():.4f}",
            'topic': f"{topic_loss.item():.4f}"
        })

    return {
        'loss': total_loss / num_batches,
        'sentiment_loss': total_sentiment_loss / num_batches,
        'topic_loss': total_topic_loss / num_batches
    }


def validate(model: nn.Module, val_loader: DataLoader, device: torch.device,
             config: dict) -> Dict[str, float]:
    """Validate model trên validation set."""
    model.eval()

    sentiment_weight = config['loss'].get('sentiment_weight', 1.0)
    topic_weight = config['loss'].get('topic_weight', 1.0)
    model_type = config['model']['model_type']
    task_mode = config["model"].get("task_mode", "multitask")

    # Mixed precision for validation
    use_amp = config['hardware'].get('mixed_precision', False) and device.type == 'cuda'

    total_loss = 0.0
    total_sentiment_loss = 0.0
    total_topic_loss = 0.0
    num_batches = 0

    # For accuracy calculation
    sentiment_preds = []
    sentiment_trues = []
    topic_preds = []
    topic_trues = []

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validation"):
            if model_type == 'bilstm':
                input_ids, attention_mask, sentiment_labels, topic_labels = batch
            else:
                input_ids, attention_mask, sentiment_labels, topic_labels = batch

            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            sentiment_labels = sentiment_labels.to(device)
            topic_labels = topic_labels.to(device)

            # Mixed precision forward pass
            with torch.cuda.amp.autocast(enabled=use_amp):
                sentiment_logits, topic_logits = model(input_ids, attention_mask)

                loss, sentiment_loss, topic_loss = compute_loss(
                    sentiment_logits, topic_logits,
                    sentiment_labels, topic_labels,
                    sentiment_weight, topic_weight,
                    task_mode
                )

            total_loss += loss.item()
            total_sentiment_loss += sentiment_loss.item()
            total_topic_loss += topic_loss.item()
            num_batches += 1

            # Collect predictions for accuracy
            if task_mode in ["multitask", "sentiment"]:
                if sentiment_logits is not None:
                    sentiment_preds.extend(sentiment_logits.argmax(dim=1).cpu().numpy())
                    sentiment_trues.extend(sentiment_labels.cpu().numpy())
            if task_mode in ["multitask", "topic"]:
                if topic_logits is not None:
                    topic_preds.extend(topic_logits.argmax(dim=1).cpu().numpy())
                    topic_trues.extend(topic_labels.cpu().numpy())

    # Calculate accuracy
    if task_mode in ["multitask", "sentiment"]:
        sentiment_acc = np.mean(np.array(sentiment_preds) == np.array(sentiment_trues))
    else:
        sentiment_acc = 0.0

    if task_mode in ["multitask", "topic"]:
        topic_acc = np.mean(np.array(topic_preds) == np.array(topic_trues))
    else:
        topic_acc = 0.0

    return {
        'loss': total_loss / num_batches,
        'sentiment_loss': total_sentiment_loss / num_batches,
        'topic_loss': total_topic_loss / num_batches,
        'sentiment_acc': sentiment_acc,
        'topic_acc': topic_acc
    }


def save_checkpoint(model: nn.Module, optimizer: torch.optim.Optimizer, scheduler,
                    epoch: int, best_val_loss: float, config: dict,
                    checkpoint_dir: str, model_type: str, is_best: bool = False):
    """Lưu checkpoint."""
    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'best_val_loss': best_val_loss,
        'config': config,
        'model_type': model_type
    }

    # Save latest checkpoint
    latest_path = os.path.join(checkpoint_dir, f'{model_type}_latest.pt')
    torch.save(checkpoint, latest_path)

    # Save best checkpoint
    if is_best:
        best_path = os.path.join(checkpoint_dir, f'{model_type}_best.pt')
        torch.save(checkpoint, best_path)
        print(f"Saved best checkpoint at epoch {epoch} with val_loss={best_val_loss:.4f}")


def load_checkpoint(checkpoint_path: str, model: nn.Module, optimizer: torch.optim.Optimizer = None,
                    scheduler = None, device: torch.device = None) -> Dict:
    """Load checkpoint để resume training."""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    # Don't load scheduler state dict - it may contain string values from old checkpoints
    # The scheduler is recreated fresh from current config
    # if scheduler and 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict']:
    #     scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    return checkpoint


def save_training_history(history: Dict, history_path: str):
    """Lưu training history vào JSON."""
    # Convert numpy types to Python types for JSON serialization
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

    history = convert(history)
    with open(history_path, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2, ensure_ascii=False)


def train(config_path: str):
    """Main training function."""
    # Load config
    config = load_config(config_path)

    # Set seed
    set_seed(config['general'].get('seed', 42))

    # Device
    device = torch.device(config['hardware'].get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"Using device: {device}")

    # Create output directories
    model_type = config['model']['model_type']
    task_mode = config["model"].get("task_mode", "multitask")
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    exp_name = config["general"].get("exp_name", f"{model_type}_{task_mode}_{timestamp}")

    results_dir = Path(config['general'].get('results_dir', 'results'))
    checkpoint_dir = results_dir / "checkpoints" / model_type / task_mode
    figures_dir = results_dir / 'figures'
    tables_dir = results_dir / 'tables'
    logs_dir = results_dir / 'logs'

    for d in [checkpoint_dir, figures_dir, tables_dir, logs_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Save config
    config_save_path = logs_dir / f'{exp_name}_config.yaml'
    with open(config_save_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)

    # Load data
    data_dir = config['general'].get('data_dir', 'data')
    train_df, val_df, test_df = load_data(data_dir)
    print(f"Data loaded: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    # Create dataloaders
    train_loader, val_loader, test_loader, tokenizer_or_vocab, pad_idx = create_dataloaders(
        config, train_df, val_df, test_df
    )
    print(f"DataLoaders created. Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    # Create model
    vocab_size = len(tokenizer_or_vocab) if model_type == 'bilstm' else None
    model = create_model(config, vocab_size).to(device)
    print(f"Model created. Parameters: {model.get_num_parameters()}")

    # Create optimizer and scheduler
    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config)

    # Training setup
    epochs = config['general'].get('epochs', 20)
    early_stopping = config['training'].get('early_stopping', True)
    patience = config['training'].get('patience', 5)

    best_val_loss = float('inf')
    patience_counter = 0
    best_epoch = 0

    # History tracking
    history = {
        'train_loss': [],
        'train_sentiment_loss': [],
        'train_topic_loss': [],
        'val_loss': [],
        'val_sentiment_loss': [],
        'val_topic_loss': [],
        'val_sentiment_acc': [],
        'val_topic_acc': [],
        'learning_rates': [],
        'task_mode': task_mode
    }

    # Resume from checkpoint if specified
    start_epoch = 0
    resume_path = config['general'].get('resume_from', None)
    if resume_path and os.path.exists(resume_path):
        checkpoint = load_checkpoint(resume_path, model, optimizer, scheduler, device)
        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint['best_val_loss']
        print(f"Resumed from epoch {start_epoch}, best_val_loss={best_val_loss:.4f}")

    print(f"Starting training for {epochs} epochs...")
    print("=" * 60)

    for epoch in range(start_epoch, epochs):
        # Train
        train_metrics = train_one_epoch(model, train_loader, optimizer, device, config, epoch + 1)

        # Validate
        val_metrics = validate(model, val_loader, device, config)

        # Learning rate
        current_lr = optimizer.param_groups[0]['lr']

        # Update history
        history['train_loss'].append(train_metrics['loss'])
        history['train_sentiment_loss'].append(train_metrics['sentiment_loss'])
        history['train_topic_loss'].append(train_metrics['topic_loss'])
        history['val_loss'].append(val_metrics['loss'])
        history['val_sentiment_loss'].append(val_metrics['sentiment_loss'])
        history['val_topic_loss'].append(val_metrics['topic_loss'])
        history['val_sentiment_acc'].append(val_metrics['sentiment_acc'])
        history['val_topic_acc'].append(val_metrics['topic_acc'])
        history['learning_rates'].append(current_lr)

        # Print metrics
        print(f"Epoch {epoch+1}/{epochs} | "
              f"Train Loss: {train_metrics['loss']:.4f} | "
              f"Val Loss: {val_metrics['loss']:.4f} | "
              f"Val Sent Acc: {val_metrics['sentiment_acc']:.4f} | "
              f"Val Topic Acc: {val_metrics['topic_acc']:.4f} | "
              f"LR: {current_lr:.2e}")

        # Scheduler step - use appropriate loss based on task_mode
        if scheduler:
            if task_mode == 'sentiment':
                scheduler.step(val_metrics['sentiment_loss'])
            elif task_mode == 'topic':
                scheduler.step(val_metrics['topic_loss'])
            else:
                scheduler.step(val_metrics['loss'])

        # Checkpoint saving - use appropriate loss based on task_mode
        if task_mode == 'sentiment':
            current_val_loss = val_metrics['sentiment_loss']
        elif task_mode == 'topic':
            current_val_loss = val_metrics['topic_loss']
        else:
            current_val_loss = val_metrics['loss']

        is_best = current_val_loss < best_val_loss
        if is_best:
            best_val_loss = current_val_loss
            best_epoch = epoch + 1
            patience_counter = 0
        else:
            patience_counter += 1

        save_checkpoint(model, optimizer, scheduler, epoch + 1, best_val_loss, config,
                       str(checkpoint_dir), model_type, is_best)

        # Save history after each epoch
        save_training_history(history, str(logs_dir / f'{exp_name}_history.json'))

        # Early stopping
        if early_stopping and patience_counter >= patience:
            print(f"Early stopping triggered after {patience} epochs without improvement.")
            break

    print("=" * 60)
    print(f"Training completed. Best epoch: {best_epoch}, Best val loss: {best_val_loss:.4f}")
    print(f"Checkpoints saved to: {checkpoint_dir}")
    print(f"History saved to: {logs_dir / f'{exp_name}_history.json'}")

    # Save final summary
    summary = {
        'model_type': model_type,
        'task_mode': task_mode,
        'exp_name': exp_name,
        'best_epoch': best_epoch,
        'best_val_loss': best_val_loss,
        'total_epochs_trained': epoch + 1,
        'final_train_loss': history['train_loss'][-1],
        'final_val_loss': history['val_loss'][-1],
        'final_val_sentiment_acc': history['val_sentiment_acc'][-1],
        'final_val_topic_acc': history['val_topic_acc'][-1],
        'config': config
    }

    summary_path = logs_dir / f'{exp_name}_summary.json'
    save_training_history(summary, str(summary_path))
    print(f"Summary saved to: {summary_path}")

    return model, history, best_epoch, best_val_loss


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train BiLSTM or PhoBERT for multi-task sentiment/topic classification")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML file")
    args = parser.parse_args()

    train(args.config)