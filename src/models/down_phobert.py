from transformers import AutoTokenizer, AutoModel

MODEL_NAME = "vinai/phobert-base-v2"

SAVE_PATH = "/mnt/data/sudent_feedback_sentiment/student-feedback-sentiment/src/models/pretrainedpretrained/phobert-base-v2"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModel.from_pretrained(MODEL_NAME)

tokenizer.save_pretrained(SAVE_PATH)
model.save_pretrained(SAVE_PATH)

print("Downloaded PhoBERT to local!")