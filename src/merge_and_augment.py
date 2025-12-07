"""Complete Data Merging and Augmentation Pipeline

Merges FMD and Mocheg datasets, then creates augmented training data.
"""

import json
import os
from collections import Counter
from typing import Dict, List


def normalize_label(label: str) -> str:
    """Normalize all labels to 3 classes: support, refute, nei."""
    label_lower = (label or "").lower().strip()
    
    # Map all variations to 3 classes
    label_map = {
        "true": "support",
        "false": "refute",
        "nei": "nei",
        "support": "support",
        "refute": "refute",
        "entailment": "support",
        "contradiction": "refute",
        "neutral": "nei",
    }
    
    return label_map.get(label_lower, "nei")


def load_jsonl(filepath: str) -> List[Dict]:
    """Load JSONL file (one JSON per line)."""
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    item = json.loads(line)
                    # Normalize label immediately
                    if 'label' in item:
                        item['label'] = normalize_label(item['label'])
                    data.append(item)
                except json.JSONDecodeError as e:
                    print(f"⚠️  Skipping invalid JSON line: {e}")
    return data


def load_json_array(filepath: str) -> List[Dict]:
    """Load JSON array file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Normalize all labels
    for item in data:
        if 'label' in item:
            item['label'] = normalize_label(item['label'])
    
    return data


def save_json_array(data: List[Dict], filepath: str):
    """Save data as JSON array."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"💾 Saved {len(data)} samples to: {filepath}")


def merge_datasets():
    """Merge FMD and Mocheg datasets."""
    print("🔄 STEP 1: Merging FMD and Mocheg Datasets")
    print("=" * 60)
    
    # Load FMD data (JSONL format)
    print("📂 Loading FMD training data...")
    fmd_train = load_jsonl('data/raw/train.json')
    print(f"   ✅ Loaded {len(fmd_train)} FMD training samples")
    
    # Load Mocheg data (JSON array)
    print("📂 Loading Mocheg processed data...")
    mocheg_train = load_json_array('data/mocheg/processed_train.json')
    print(f"   ✅ Loaded {len(mocheg_train)} Mocheg training samples")
    
    # Merge datasets
    print("\n🔗 Merging datasets...")
    merged_train = fmd_train + mocheg_train
    print(f"   ✅ Total merged samples: {len(merged_train)}")
    
    # Check label distribution
    labels = [d['label'] for d in merged_train]
    label_dist = Counter(labels)
    print("\n📊 Merged Dataset Label Distribution:")
    for label, count in label_dist.items():
        pct = count / len(merged_train) * 100
        print(f"   {label}: {count} ({pct:.1f}%)")
    
    # Save merged dataset
    output_path = 'data/merged/full_merged_train.json'
    save_json_array(merged_train, output_path)
    
    return merged_train


def oversample_fmd(merged_data: List[Dict], oversample_factor: int = 5):
    """Oversample FMD data to balance with Mocheg."""
    print("\n🔄 STEP 2: Oversampling FMD Data")
    print("=" * 60)
    
    fmd_data = [d for d in merged_data if d.get('source') != 'mocheg']
    mocheg_data = [d for d in merged_data if d.get('source') == 'mocheg']
    
    print(f"📊 Original FMD samples: {len(fmd_data)}")
    print(f"📊 Mocheg samples: {len(mocheg_data)}")
    
    # Oversample FMD by repeating
    print(f"\n🔁 Oversampling FMD data {oversample_factor}x...")
    oversampled_fmd = fmd_data * oversample_factor
    print(f"   ✅ Oversampled FMD samples: {len(oversampled_fmd)}")
    
    # Combine oversampled FMD with Mocheg
    final_data = oversampled_fmd + mocheg_data
    print(f"   ✅ Total augmented samples: {len(final_data)}")
    
    # Check label distribution
    labels = [d['label'] for d in final_data]
    label_dist = Counter(labels)
    print("\n📊 Augmented Dataset Label Distribution:")
    for label, count in label_dist.items():
        pct = count / len(final_data) * 100
        print(f"   {label}: {count} ({pct:.1f}%)")
    
    # Save augmented dataset
    output_path = 'data/merged/augmented_train.json'
    save_json_array(final_data, output_path)
    
    return final_data


def create_client_splits(augmented_data: List[Dict]):
    """Split augmented data for FL clients."""
    print("\n🔄 STEP 3: Creating FL Client Splits")
    print("=" * 60)
    
    import random
    random.seed(42)
    
    # Shuffle data
    data_copy = augmented_data.copy()
    random.shuffle(data_copy)
    
    # Split into 2 clients
    mid_point = len(data_copy) // 2
    client1_data = data_copy[:mid_point]
    client2_data = data_copy[mid_point:]
    
    print(f"📊 Client 1 samples: {len(client1_data)}")
    print(f"📊 Client 2 samples: {len(client2_data)}")
    
    # Save client splits
    save_json_array(client1_data, 'data/merged/client1_train_augmented.json')
    save_json_array(client2_data, 'data/merged/client2_train_augmented.json')
    
    return client1_data, client2_data


def main():
    """Run complete merging and augmentation pipeline."""
    print("🚀 Complete Data Merging and Augmentation Pipeline")
    print("=" * 60)
    print()
    
    try:
        # Step 1: Merge FMD and Mocheg
        merged_data = merge_datasets()
        
        # Step 2: Oversample FMD data 5x
        augmented_data = oversample_fmd(merged_data, oversample_factor=5)
        
        # Step 3: Create client splits
        client1_data, client2_data = create_client_splits(augmented_data)
        
        print("\n" + "=" * 60)
        print("✅ PIPELINE COMPLETE!")
        print("=" * 60)
        print("\n📁 Generated Files:")
        print("   1. data/merged/full_merged_train.json")
        print("   2. data/merged/augmented_train.json")
        print("   3. data/merged/client1_train_augmented.json")
        print("   4. data/merged/client2_train_augmented.json")
        
        print("\n🎯 Next Steps:")
        print("   Run FL training with augmented data:")
        print("   python src/fl_server.py --augmented")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
