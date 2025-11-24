import os
import json
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from transformers import AutoTokenizer
from retrieval_utils import extract_contexts_from_record, label_to_nli
from sentence_transformers import InputExample

# Paths for raw data
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
TRAIN_PATH = os.path.join(BASE_DIR, "data/raw/train.json")
TEST_PATH = os.path.join(BASE_DIR, "data/raw/test.json")

# Tokenizer
tokenizer = AutoTokenizer.from_pretrained("prajjwal1/bert-tiny")


class FMDDataset(Dataset):
    def __init__(self, filepath, tokenizer, max_len=256, has_labels=True):
        self.data = []
        self.has_labels = has_labels

        if not isinstance(filepath, str):
            # If filepath is a list of records, use it directly
            if isinstance(filepath, list):
                data_list = filepath
            else:
                raise TypeError(f"Expected string file path or list of records, got {type(filepath)}")
        else:
            data_list = []
            with open(filepath, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    data_list.append(item)

        for item in data_list:
            # Combine claim + justification if available
            claim = item.get("claim", "")
            justification = item.get("justification", "")
            if justification and justification.strip():
                text = claim + " " + justification
            else:
                text = claim

            entry = {
                "text": text,
                "claim": claim,
                "justification": justification,
                "evidence": item.get("evidence", ""),
                "context": item.get("context", "")
            }

            if has_labels:
                # Try to get label from item
                if "label" in item:
                    label_str = item["label"].lower().strip()
                else:
                    # Extract label from justification
                    just = justification.lower()
                    if "true" in just and "false" not in just:
                        label_str = "support"
                    elif "false" in just and "true" not in just:
                        label_str = "refute"
                    elif "mixture" in just or "mostly" in just:
                        label_str = "nei"
                    else:
                        label_str = "nei"  # default

                # Normalize label values
                if label_str in ["support", "true", "supported"]:
                    entry["label"] = "support"
                elif label_str in ["refute", "false", "refuted"]:
                    entry["label"] = "refute"
                elif label_str in ["nei", "unknown", "not enough info"]:
                    entry["label"] = "nei"
                else:
                    print(f"⚠️ Skipping sample with unexpected label: {label_str}")
                    continue  # Skip this sample

            self.data.append(entry)

        # Label map
        self.label_map = {"support": 0, "refute": 1, "nei": 2}
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        encoding = self.tokenizer(
            item["text"],
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt"
        )

        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)

        if self.has_labels and "label" in item:
            label = self.label_map[item["label"]]
            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "label": torch.tensor(label)
            }
        else:
            return {"input_ids": input_ids, "attention_mask": attention_mask}


def prepare_and_save_datasets():
    """
    Prepare datasets and save them to disk for later loading.
    """
    print(f"Loading training data from {TRAIN_PATH}")
    print(f"Loading test data from {TEST_PATH}")

    full_dataset = FMDDataset(TRAIN_PATH, tokenizer, has_labels=True)
    test_dataset = FMDDataset(TEST_PATH, tokenizer, has_labels=True)

    print(f"Loaded {len(full_dataset)} train samples and {len(test_dataset)} test samples.")

    # Non-IID split for 2 clients (60/40)
    client1_size = int(0.6 * len(full_dataset))
    client2_size = len(full_dataset) - client1_size
    client1_dataset, client2_dataset = random_split(full_dataset, [client1_size, client2_size])

    # Further split each client's data into train and test (80/20)
    client1_train_size = int(0.8 * len(client1_dataset))
    client1_test_size = len(client1_dataset) - client1_train_size
    client1_train, client1_test = random_split(client1_dataset, [client1_train_size, client1_test_size])

    client2_train_size = int(0.8 * len(client2_dataset))
    client2_test_size = len(client2_dataset) - client2_train_size
    client2_train, client2_test = random_split(client2_dataset, [client2_train_size, client2_test_size])

    # Save processed data to data/processed/
    processed_dir = os.path.join(BASE_DIR, "data/processed")
    os.makedirs(processed_dir, exist_ok=True)

    # Extract and save data
    datasets = {
        "client1_train": client1_train,
        "client1_test": client1_test,
        "client2_train": client2_train,
        "client2_test": client2_test,
        "global_test": test_dataset
    }

    for name, dataset in datasets.items():
        dataset_data = [full_dataset.data[i] for i in dataset.indices] if hasattr(dataset, "indices") else dataset.data
        with open(os.path.join(processed_dir, f"{name}.json"), "w", encoding="utf-8") as f:
            json.dump(dataset_data, f, indent=2)

    print(f"Saved processed data to {processed_dir}")


def load_datasets():
    """
    Load datasets from disk.

    Returns:
        dict: A dictionary containing DataLoader objects for each dataset.
    """
    processed_dir = os.path.join(BASE_DIR, "data/processed")

    datasets = {}
    for name in ["client1_train", "client1_test", "client2_train", "client2_test", "global_test"]:
        path = os.path.join(processed_dir, f"{name}.json")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        datasets[name] = FMDDataset(data, tokenizer, has_labels="test" not in name)

    return datasets


def get_dataloaders(batch_size=16):
    client1_train, client1_test, client2_train, client2_test, test_dataset = prepare_datasets()

    client1_train_loader = DataLoader(client1_train, batch_size=batch_size, shuffle=True)
    client1_test_loader = DataLoader(client1_test, batch_size=batch_size)
    client2_train_loader = DataLoader(client2_train, batch_size=batch_size, shuffle=True)
    client2_test_loader = DataLoader(client2_test, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    return client1_train_loader, client1_test_loader, client2_train_loader, client2_test_loader, test_loader


def inspect_samples(dataloader, n=3):
    print("\n🔎 Inspecting a few samples...")
    batch = next(iter(dataloader))
    for i in range(min(n, len(batch["label"]))):
        print(f"Text {i+1}:")
        print(tokenizer.decode(batch["input_ids"][i], skip_special_tokens=True))
        print(f"Label: {batch['label'][i].item()}\n")


def prepare_nli_pairs(records, max_pairs_per_sample=1, balance_data=True):
    """
    Prepare NLI pairs for training: claim + context -> label
    Optionally balance classes by oversampling minority classes.
    """
    from collections import Counter
    import random
    
    pairs = []
    pairs_by_label = {0: [], 1: [], 2: []}  # 0=refute, 1=nei, 2=support
    
    for r in records:
        claim = r.get('claim', '')
        if not claim:
            continue
        contexts = extract_contexts_from_record(r, max_sentences=3)
        if not contexts:
            continue
        label = r.get('label')
        y = label_to_nli(label)
        for ctx in contexts[:max_pairs_per_sample]:
            pair = InputExample(texts=[claim, ctx], label=int(y))
            pairs_by_label[int(y)].append(pair)
    
    if balance_data:
        # Find max class size
        max_size = max(len(pairs_by_label[i]) for i in range(3))
        print(f"📊 Original class sizes: refute={len(pairs_by_label[0])}, nei={len(pairs_by_label[1])}, support={len(pairs_by_label[2])}")
        
        # Oversample minority classes
        balanced_pairs = []
        for label_idx in range(3):
            current_pairs = pairs_by_label[label_idx]
            if len(current_pairs) < max_size:
                # Oversample by random sampling with replacement
                oversampled = random.choices(current_pairs, k=max_size)
                balanced_pairs.extend(oversampled)
            else:
                balanced_pairs.extend(current_pairs)
        
        print(f"✅ Balanced dataset: {max_size} samples per class, total={len(balanced_pairs)}")
        random.shuffle(balanced_pairs)
        return balanced_pairs
    else:
        # Return unbalanced
        all_pairs = []
        for label_pairs in pairs_by_label.values():
            all_pairs.extend(label_pairs)
        random.shuffle(all_pairs)
        return all_pairs


if __name__ == "__main__":
    prepare_and_save_datasets()
    datasets = load_datasets()

    c1_train = datasets["client1_train"]
    c1_test = datasets["client1_test"]
    c2_train = datasets["client2_train"]
    c2_test = datasets["client2_test"]
    test = datasets["global_test"]

    print(f"Client1 train samples: {len(c1_train)} | Client1 test samples: {len(c1_test)}")
    print(f"Client2 train samples: {len(c2_train)} | Client2 test samples: {len(c2_test)}")
    print(f"Global test samples: {len(test)}")
    inspect_samples(DataLoader(c1_train, batch_size=16))
