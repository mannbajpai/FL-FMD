import torch
from torch import nn, optim
from tqdm import tqdm
from torch.utils.data import DataLoader

# Import dataset prep
from data_prep import get_dataloaders, tokenizer, load_datasets
from ipfs_utils import upload_weights_to_ipfs
from config_utils import load_model_config
from model import create_tokenizer_and_model


# Simple LLM classifier wrapper
class SimpleClassifier(nn.Module):
    def __init__(self, base_model, num_labels=3):
        super().__init__()
        self.base = base_model
        hidden_size = base_model.config.hidden_size  # dynamically detect hidden size
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids, attention_mask):
        outputs = self.base(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0]  # CLS token embedding
        pooled = self.dropout(pooled)
        logits = self.fc(pooled)
        return logits


def train_one_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for batch in tqdm(dataloader, desc="Training", leave=False):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)   # ✅ FIXED ("label", not "labels")

        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)


def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            if "label" not in batch:
                # unlabeled test data → just forward pass (no loss/acc)
                logits = model(input_ids, attention_mask)
                continue

            labels = batch["label"].to(device)

            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            total_loss += loss.item()

            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = correct / total if total > 0 else 0.0
    loss_avg = total_loss / len(dataloader) if total > 0 else 0.0

    if total > 0:
        from sklearn.metrics import f1_score, precision_score, recall_score
        f1 = f1_score(all_labels, all_preds, average='macro')
        precision = precision_score(all_labels, all_preds, average='macro')
        recall = recall_score(all_labels, all_preds, average='macro')
    else:
        f1 = precision = recall = 0.0

    return loss_avg, acc, f1, precision, recall



# Load model configuration
config = load_model_config()

def run_client(client_id, base_model=None, epochs=1, lr=1e-4):
    # Load preprocessed datasets
    datasets = load_datasets()

    if client_id == 1:
        train_dataloader = DataLoader(datasets["client1_train"], batch_size=config.get("batch_size"), shuffle=True)
        val_dataloader = DataLoader(datasets["client1_test"], batch_size=config.get("batch_size"))
    elif client_id == 2:
        train_dataloader = DataLoader(datasets["client2_train"], batch_size=config.get("batch_size"), shuffle=True)
        val_dataloader = DataLoader(datasets["client2_test"], batch_size=config.get("batch_size"))
    else:
        raise ValueError("Invalid client_id. Must be 1 or 2.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Use the centralized configuration for model initialization
    if base_model is None:
        _, base_model = create_tokenizer_and_model()

    model = SimpleClassifier(base_model).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    print(f"\n🚀 Starting training on Client {client_id} with {len(train_dataloader)} train batches and {len(val_dataloader)} val batches")

    for epoch in range(epochs):
        train_loss = train_one_epoch(model, train_dataloader, optimizer, criterion, device)
        val_loss, val_acc, val_f1, val_prec, val_rec = evaluate(model, val_dataloader, criterion, device)
        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")

    # Push trained weights to IPFS and return hash
    ipfs_hash, upload_time = upload_weights_to_ipfs(model.state_dict(), client_id)
    print(f"Client {client_id} weights uploaded to IPFS: {ipfs_hash} (Upload time: {upload_time:.4f}s)")
    return ipfs_hash
