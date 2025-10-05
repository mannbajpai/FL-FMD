import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report
from config_utils import load_model_config

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model configuration
config = load_model_config()


class FMDataset(Dataset):
    """
    Dataset for Financial Misinfo Classification.
    - Uses "text" and "label" fields.
    - If label is missing (for unlabeled test data), returns -1.
    """
    def __init__(self, records, tokenizer, max_length=128):
        self.texts = [r["text"] for r in records]
        self.label_map = {"support": 0, "refute": 1, "nei": 2}
        self.labels = [self.label_map.get(r.get("label", "nei"), -1) if r.get("label") else -1 for r in records]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        if self.labels[idx] != -1:
            item["label"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def train_one_epoch(model, dataloader, lr=2e-5):
    model.train()
    optimizer = AdamW(model.parameters(), lr=lr)
    total_loss = 0.0

    for batch in dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        loss = outputs.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
        total_loss += loss.item() * batch["label"].size(0)

    return total_loss / len(dataloader.dataset) if len(dataloader.dataset) > 0 else 0.0


def evaluate(model, dataloader):
    """
    Evaluates loss + accuracy + F1, precision, recall if labels exist.
    If dataset has no labels, just runs inference without erroring.
    """
    model.eval()
    total_loss = 0.0
    preds, trues = [], []
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            if "label" not in batch:  # unlabeled inference case
                _ = model(input_ids, attention_mask)
                continue

            labels = batch["label"].to(device)
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)
            preds.extend(torch.argmax(logits, dim=-1).cpu().numpy().tolist())
            trues.extend(labels.cpu().numpy().tolist())

    avg_loss = total_loss / len(dataloader.dataset) if len(dataloader.dataset) > 0 and len(trues) > 0 else 0.0
    acc = accuracy_score(trues, preds) if len(trues) > 0 else 0.0
    f1 = f1_score(trues, preds, average='macro') if len(trues) > 0 else 0.0
    precision = precision_score(trues, preds, average='macro') if len(trues) > 0 else 0.0
    recall = recall_score(trues, preds, average='macro') if len(trues) > 0 else 0.0

    return avg_loss, acc, f1, precision, recall, trues, preds


def save_state_dict(model, path):
    torch.save(model.state_dict(), path)


def load_state_dict_to_model(model, path):
    state = torch.load(path, map_location=device)
    model.load_state_dict(state)


def create_tokenizer_and_model():
    """
    Create tokenizer and model based on the configuration.

    Returns:
        tuple: Tokenizer and model instances.
    """
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
    base_model = AutoModel.from_pretrained(config["model_name"])
    return tokenizer, base_model
