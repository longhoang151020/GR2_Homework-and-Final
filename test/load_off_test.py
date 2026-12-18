from transformers import AutoTokenizer, AutoModel

MODEL_PATH = "/mnt/data/sudent_feedback_sentiment/student-feedback-sentiment/src/models/pretrained/phobert-base-v2"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

model = AutoModel.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

print("Load local PhoBERT successfully!")