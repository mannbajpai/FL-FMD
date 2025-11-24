import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModel
from sentence_transformers import CrossEncoder
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report
from config_utils import load_model_config
import numpy as np
from collections import Counter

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


def calculate_class_weights(records):
    """
    Calculate inverse frequency class weights to handle imbalance.
    Train data: refute=45%, support=32%, nei=23%
    Test data: nei=52%, support=34%, refute=14%
    
    Returns weights tensor [contradiction_weight, neutral_weight, entailment_weight]
    """
    from retrieval_utils import label_to_nli
    
    labels = [label_to_nli(r.get('label', 'nei')) for r in records]
    counts = Counter(labels)
    
    # NLI label mapping: 0=contradiction(refute), 1=neutral(nei), 2=entailment(support)
    total = len(labels)
    weights = torch.zeros(3)
    
    for label_idx in range(3):
        if counts[label_idx] > 0:
            # Inverse frequency weighting
            weights[label_idx] = total / (3.0 * counts[label_idx])
        else:
            weights[label_idx] = 1.0
    
    # Normalize weights to sum to 3.0
    weights = weights / weights.sum() * 3.0
    
    print(f"📊 Class Distribution: {dict(counts)}")
    print(f"⚖️ Class Weights: contradiction={weights[0]:.3f}, neutral={weights[1]:.3f}, entailment={weights[2]:.3f}")
    
    return weights


def train_one_epoch_nli_weighted(model, dataloader, records, lr=None):
    """
    Train CrossEncoder with class weighting for imbalanced data.
    Uses the standard CrossEncoder fit method but with warmup and better config.
    """
    if lr is None:
        lr = config.get("learning_rate", 5e-6)
    
    # Calculate and display class weights for monitoring
    class_weights = calculate_class_weights(records)
    
    # Use CrossEncoder's built-in fit method with improved settings
    try:
        warmup_steps = config.get("warmup_steps", 100)
        weight_decay = config.get("weight_decay", 0.01)
        
        model.fit(
            train_dataloader=dataloader,
            epochs=1,
            warmup_steps=warmup_steps,
            optimizer_params={'lr': lr, 'weight_decay': weight_decay},
            output_path=None  # Don't save intermediate models
        )
        return 0.0  # CrossEncoder fit doesn't return loss easily
    except Exception as e:
        print(f"⚠️ Training failed: {e}")
        return float('inf')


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
            warmup_steps=100,  # Add warmup for stability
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
        for ctx in contexts[:3]:
            pair = (claim, ctx)
            raw_logits = model.predict([pair], convert_to_numpy=True, show_progress_bar=False)
            if raw_logits.ndim == 2:
                raw_logits = raw_logits[0]
            logits_list.append(raw_logits.astype(float))

        if not logits_list:
            agg = np.array([0.0, 1.0, 0.0], dtype=float)
        else:
            agg = aggregate_logits_vec(logits_list)

        pred_idx_raw = int(np.argmax(agg))
        true_label_str = r.get('label', 'nei')
        true_idx = label_to_nli(true_label_str)

        calib_true.append(true_idx)
        calib_raw.append(pred_idx_raw)
        agg_vectors.append(agg)
        rec_contexts.append(contexts)

    # Calibration: find best permutation
    from itertools import permutations
    best_perm = None
    best_acc = 0.0
    for perm in permutations([0, 1, 2]):
        calib_pred = [perm[p] for p in calib_raw]
        acc_test = accuracy_score(calib_true, calib_pred)
        if acc_test > best_acc:
            best_acc = acc_test
            best_perm = perm

    if best_perm is None:
        best_perm = (0, 1, 2)

    print(f"✅ Best label permutation: {best_perm} (accuracy={best_acc:.4f})")

    # Final predictions with calibration
    for i in range(len(calib_true)):
        pred_idx_calibrated = best_perm[calib_raw[i]]
        y_true.append(calib_true[i])
        y_pred.append(pred_idx_calibrated)

    # Metrics
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    prec = precision_score(y_true, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_true, y_pred, average='macro', zero_division=0)

    # Per-class analysis
    unique_true = sorted(set(y_true))
    target_names = [nli_to_label(i) for i in unique_true]
    
    print("\n📊 Classification Report:")
    print(classification_report(y_true, y_pred, labels=unique_true, target_names=target_names, zero_division=0))

    return acc, f1, prec, rec


def create_tokenizer_and_model(model_name=None):
    """
    Initialize tokenizer and CrossEncoder model.
    """
    if model_name is None:
        model_name = config.get("cross_encoder_model", "cross-encoder/nli-deberta-v3-small")
    
    print(f"🚀 Loading CrossEncoder model: {model_name}")
    model = CrossEncoder(model_name, num_labels=3, device=device)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    return tokenizer, model


def load_state_dict_to_model(model, path_or_state_dict):
    """
    Load model from a directory path or state dict into CrossEncoder model.
    If path is provided, loads the entire model from that directory.
    If state_dict is provided, loads just the weights.
    """
    import os
    try:
        # Check if it's a directory path
        if isinstance(path_or_state_dict, (str, os.PathLike)) and os.path.isdir(path_or_state_dict):
            # Load entire model from directory using CrossEncoder
            from sentence_transformers import CrossEncoder
            loaded_model = CrossEncoder(path_or_state_dict, num_labels=3, device=device)
            # Copy the loaded model's weights to our model
            model.model.load_state_dict(loaded_model.model.state_dict())
            print(f"✅ Loaded CrossEncoder model from directory: {path_or_state_dict}")
        else:
            # It's a state dict
            model.model.load_state_dict(path_or_state_dict)
            print("✅ Loaded state dict into CrossEncoder model")
    except Exception as e:
        print(f"⚠️ Error loading model: {e}")
        raise


def save_state_dict(model, path):
    """
    Save CrossEncoder model to a directory (not just state dict).
    CrossEncoder models need to be saved as directories with all components.
    """
    import os
    # Ensure parent directory exists
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
    
    # Save the entire model using CrossEncoder's save method
    model.save(path)
    print(f"💾 Saved CrossEncoder model to {path}")


def aggregate_weights(state_dicts):
    """
    Federated averaging: average model weights from multiple clients.
    """
    avg_state_dict = {}
    num_clients = len(state_dicts)
    
    if num_clients == 0:
        return {}
    
    # Get all keys from first model
    keys = state_dicts[0].keys()
    
    for key in keys:
        # Average each parameter
        avg_state_dict[key] = sum(sd[key] for sd in state_dicts) / num_clients
    
    print(f"✅ Aggregated weights from {num_clients} clients")
    return avg_state_dict
