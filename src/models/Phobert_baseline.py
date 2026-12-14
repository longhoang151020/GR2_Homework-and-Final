import torch 
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from torch.optim import AdamW
from underthesea import word_tokenize
from sklearn.metrics import classification_report, f1_score 
import pandas as pd 
import numpy as np 
from tqdm import tqdm 
import wandb 
import re
import unicodedata
import random

MODEL_NAME  = "vinai/phobert-base-v2"
MAX_LEN = 33
BATCH_SIZE = 24 
EPOCHS = 5 
LEARNING_RATE = 2e-5
SEED = [42,125,2026]
NUM_CLASSES  = 3
TYPE_TRAIN = ["yes","no"]
DEVICE  =  torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"ĐANG DÙNG {DEVICE} ĐỂ CHẠY")

df = pd.read_csv("/mnt/data/sudent_feedback_sentiment/student-feedback-sentiment/data/train/train.csv")
val = pd.read_csv("/mnt/data/sudent_feedback_sentiment/student-feedback-sentiment/data/validation/validation.csv")
test = pd.read_csv("/mnt/data/sudent_feedback_sentiment/student-feedback-sentiment/data/test/test.csv")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def segment_text(text): 
    return word_tokenize(str(text), format= "text")

def normalize_nfc_space(text: str) -> str:
    text = unicodedata.normalize("NFC", text)   # chuẩn hóa dấu tiếng Việt
    text = re.sub(r"\s+", " ", text)            # gom nhiều khoảng trắng/xuống dòng thành 1
    return text.strip()

def preprocessed(df, replace_slide_code: bool):
    df["sentence"] =df["sentence"].map(normalize_nfc_space)
    if replace_slide_code:
        df["sentence"] = df["sentence"].str.replace(
            r"\b(slide|slides|code)\b", "nội dung", regex=True, case=False
        )
    df["segment_sentence"] = df["sentence"].apply(segment_text)
    return df


print("ĐANG TÁCH TỪ TIẾNG VIỆT")


df_no_trans = preprocessed(df.copy(),False)
df_trans = preprocessed(df.copy(),True)
val_no_trans = preprocessed(val.copy(), False)
val_trans    = preprocessed(val.copy(), True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

class SentimentDataset(Dataset):
    def __init__(self, texts,labels,tokenizer,max_len):
        self.texts = texts
        self.labels = labels 
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self,idx):
        text = self.texts[idx]
        label = self.labels[idx]


        encoding = self.tokenizer(
            text,
            truncation = True,
            max_length = self.max_len,
            padding = "max_length",
            return_tensors = 'pt'
        )
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': torch.tensor(label, dtype=torch.long)
        }

for seed in SEED: 
    for type in TYPE_TRAIN:
        print(f"\nSeed: {seed} | Experiment: {type}")
        set_seed(42)
        generator = torch.Generator()
        generator.manual_seed(seed)

        if type == "yes":
            tr = "trans"
            wandb.init(
            project = "sentiment_predict",
            name = f"Phobert_{tr}_seed{seed}",
            config= {"learning_rate": LEARNING_RATE, "epochs": EPOCHS, "batch_size": BATCH_SIZE,"architecture": "PhoBert","seed":seed,"preprocessed": tr},
            reinit = True
        )
            train_dataset = SentimentDataset(df_trans["segment_sentence"],df_trans["sentiment"],tokenizer,MAX_LEN )
            train_loader = DataLoader(train_dataset,batch_size = BATCH_SIZE,shuffle = True,generator= generator)
            val_dataset = SentimentDataset(val_trans["segment_sentence"],val_trans["sentiment"],tokenizer,MAX_LEN )
            val_loader = DataLoader(val_dataset,batch_size = BATCH_SIZE,shuffle = False)
        else:
            tr = "no_trans"
            wandb.init(
            project = "sentiment_predict",
            name = f"PhoBert_{tr}_seed_{seed}",
            config= {"learning_rate": LEARNING_RATE, "epochs": EPOCHS, "batch_size": BATCH_SIZE,"architecture": "PhoBert","seed" : seed},
            reinit = True
        )
            train_dataset = SentimentDataset(df_no_trans["segment_sentence"],df_no_trans["sentiment"],tokenizer,MAX_LEN )
            train_loader = DataLoader(train_dataset,batch_size = BATCH_SIZE,shuffle = True,generator= generator)
            val_dataset = SentimentDataset(val_no_trans["segment_sentence"],val_no_trans["sentiment"],tokenizer,MAX_LEN )
            val_loader = DataLoader(val_dataset,batch_size = BATCH_SIZE,shuffle = False)

        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME,num_labels = NUM_CLASSES)
        model.to(DEVICE)
        optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
        total_steps = len(train_loader) * EPOCHS
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

        for epoch in range(EPOCHS): 
            print(f"\n---- Epoch {epoch + 1} / {EPOCHS} ---")  

            model.train()
            total_train_loss = 0
            for batch in tqdm(train_loader,desc = "Training"): 
                optimizer.zero_grad()

                input_ids = batch["input_ids"].to(DEVICE)
                attention_mask = batch["attention_mask"].to(DEVICE)
                labels = batch["labels"].to(DEVICE)

                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss
                total_train_loss += loss.item()

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) # Chống bùng nổ gradient
                optimizer.step()
                scheduler.step()       
            
            avg_train_loss = total_train_loss / len(train_loader)

            model.eval()
            val_preds, val_targets = [], []
            total_val_loss = 0

            with torch.no_grad():
                for batch in tqdm(val_loader, desc="Evaluating"):
                    input_ids = batch['input_ids'].to(DEVICE)
                    attention_mask = batch['attention_mask'].to(DEVICE)
                    labels = batch['labels'].to(DEVICE)

                    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    total_val_loss += outputs.loss.item()

                    preds = torch.argmax(outputs.logits, dim=1)
                    val_preds.extend(preds.cpu().numpy())
                    val_targets.extend(labels.cpu().numpy())

            avg_val_loss = total_val_loss / len(val_loader)
            macro_f1 = f1_score(val_targets, val_preds, average='macro')

            wandb.log({"epoch": epoch + 1,"avg_train_loss": avg_train_loss, "avg_val_loss": avg_val_loss, "val_macro_F1": macro_f1})

            

            print(f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Macro-F1: {macro_f1:.4f}")
        report = classification_report(val_targets, val_preds, digits=4,output_dict=True)
        report_df = pd.DataFrame(report).transpose()
        wandb.log({"classification_report": wandb.Table(dataframe = report_df.reset_index())})
        print("\n=== BÁO CÁO ĐÁNH GIÁ CHI TIẾT ===")
        print(classification_report(val_targets, val_preds, digits=4))
        wandb.finish()