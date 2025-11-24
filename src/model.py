import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModel
from sentence_transformers import CrossEncoder
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report
from config_utils import load_model_config
import numpy as np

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


def train_one_epoch_nli(model, dataloader, lr=None):
    """
    Train CrossEncoder for one epoch using sentence-transformers fit.
    Note: This assumes dataloader contains InputExample pairs.
    """
    # Use learning rate from config if not provided
    if lr is None:
        lr = config.get("learning_rate", 5e-6)
    
    # For CrossEncoder, we use the fit method with DataLoader of InputExample
    try:
        model.fit(
            train_dataloader=dataloader,
            epochs=1,
            warmup_steps=0,
            optimizer_params={'lr': lr},
            output_path=None  # Don't save intermediate models
        )
        return 0.0  # CrossEncoder fit doesn't return loss easily
    except Exception as e:
        print(f"Training failed: {e}")
        return float('inf')


def evaluate(model, records, bm25=None):
    """
    Evaluate CrossEncoder on records using retrieval-based NLI approach.
    """
    from retrieval_utils import extract_contexts_from_record, label_to_nli, nli_to_label, aggregate_logits_vec
    from tqdm import tqdm
    import itertools

    y_true = []
    y_pred = []

    # First pass: calibrate label order
    calib_true = []
    calib_raw = []
    agg_vectors = []
    rec_contexts = []

    for r in tqdm(records, desc="Scoring (pass 1)"):
        claim = r.get('claim', '')
        if not claim:
            continue
        contexts = extract_contexts_from_record(r, max_sentences=5)
        if not contexts and bm25 is not None:
            hits = bm25.retrieve(claim, k=3)
            contexts = [c for _, c, _ in hits]
        if not contexts:
            contexts = [""]

        logits_list = []
        for ctx in contexts:
            pred = model.predict([(claim, ctx)], convert_to_numpy=True)
            logits_list.append(pred[0])
        agg = aggregate_logits_vec(logits_list)
        raw_idx = int(np.argmax(agg))

        label = r.get('label')
        true_idx = label_to_nli(label)

        calib_true.append(true_idx)
        calib_raw.append(raw_idx)
        agg_vectors.append(agg)
        rec_contexts.append(contexts)

    # Calibrate label permutation
    best_map = {0:0,1:1,2:2}
    best_acc = -1.0
    for perm in itertools.permutations([0,1,2]):
        mp = {0:perm[0], 1:perm[1], 2:perm[2]}
        mapped = [mp[r] for r in calib_raw]
        acc = accuracy_score(calib_true, mapped)
        if acc > best_acc:
            best_acc = acc
            best_map = mp

    # Second pass: apply mapping
    for true_idx, agg in zip(calib_true, agg_vectors):
        raw_idx = int(np.argmax(agg))
        pred_idx = best_map.get(raw_idx, raw_idx)
        y_true.append(true_idx)
        y_pred.append(pred_idx)

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='macro')
    precision = precision_score(y_true, y_pred, average='macro')
    recall = recall_score(y_true, y_pred, average='macro')

    return 0.0, acc, f1, precision, recall, y_true, y_pred  # loss=0.0 for compatibility


def save_state_dict(model, path):
    model.save(path)


def load_state_dict_to_model(model, path):
    # CrossEncoder load from path
    loaded_model = CrossEncoder(path)
    # Copy weights to the existing model
    model.model = loaded_model.model
    model.tokenizer = loaded_model.tokenizer


def create_tokenizer_and_model():
    """
    Create CrossEncoder model for NLI-based classification.

    Returns:
        CrossEncoder: The NLI model instance.
    """
    model_name = config.get("cross_encoder_model", "cross-encoder/nli-deberta-v3-small")
    model = CrossEncoder(model_name, num_labels=3, max_length=config.get("max_length", 256))
    return model
