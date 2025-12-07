"""Mocheg Dataset Processor

Downloads and processes the Mocheg general domain fact-checking dataset.
Mocheg source: https://github.com/PLUM-Lab/Mocheg

NOTE: We only download lightweight JSON metadata (~5-10MB), NOT the full 70GB dataset.
The full dataset includes raw HTML and images which we don't need.

Dataset details:
- 33,880 ruling statements from Snopes and PolitiFact (JSON metadata only)
- General domain (not financial-specific)
- Labels: true, mostly-true, half-true, mostly-false, false, pants-fire

Practical usage:
- Small test: 1,000 samples (~2 hours augmentation)
- Medium: 5,000 samples (~6 hours augmentation)
- Full: 33,880 samples (~10-12 hours augmentation)
"""

import json
import os
from collections import Counter
from typing import Dict, List

import requests


class MochegProcessor:
    """Download and process Mocheg dataset for data augmentation."""

    # Mocheg GitHub raw data URLs
    MOCHEG_URLS = {
        "train": "https://raw.githubusercontent.com/PLUM-Lab/Mocheg/main/data/train.json",
        "dev": "https://raw.githubusercontent.com/PLUM-Lab/Mocheg/main/data/dev.json",
        "test": "https://raw.githubusercontent.com/PLUM-Lab/Mocheg/main/data/test.json",
    }

    def __init__(self, output_dir: str = "data/mocheg"):
        """Initialize Mocheg processor.

        Args:
            output_dir: Directory to save processed Mocheg data.
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def download_mocheg(self, split: str = "train", max_samples: int = None) -> List[Dict]:
        """Download Mocheg dataset from GitHub (lightweight JSON only).

        Args:
            split: Dataset split ('train', 'dev', 'test').
            max_samples: Maximum number of samples to download (None = all).
                        Recommended: 1000 (test), 5000 (medium), None (full)

        Returns:
            List of Mocheg examples.
        """
        url = self.MOCHEG_URLS.get(split)
        if not url:
            raise ValueError(
                f"Invalid split: {split}. Choose from {list(self.MOCHEG_URLS.keys())}"
            )

        print(f"📥 Downloading Mocheg {split} split from GitHub...")

        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()

            data = response.json()
            print(f"✅ Downloaded {len(data)} examples")

            if max_samples and len(data) > max_samples:
                print(f"🎲 Sampling {max_samples} examples from {len(data)}")
                import random
                data = random.sample(data, max_samples)

            output_path = os.path.join(self.output_dir, f"raw_{split}.json")
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

            print(f"💾 Saved to: {output_path}")
            return data

        except requests.RequestException as e:
            print(f"❌ Download failed: {e}")
            print("💡 Manual download: Visit https://github.com/PLUM-Lab/Mocheg")
            return []

    def map_label(self, original_label: str) -> str:
        """Map Mocheg labels to FMD format (support/refute/nei)."""
        label_lower = (original_label or "").lower().strip()

        label_map = {
            "true": "support",
            "mostly-true": "support",
            "mostly true": "support",
            "half-true": "nei",
            "half true": "nei",
            "mostly-false": "refute",
            "mostly false": "refute",
            "false": "refute",
            "pants-fire": "refute",
            "pants fire": "refute",
            "mixture": "nei",
            "unproven": "nei",
        }

        return label_map.get(label_lower, "nei")

    def process_mocheg_data(self, raw_data: List[Dict]) -> List[Dict]:
        """Process raw Mocheg data into FMD-compatible format.

        Args:
            raw_data: Raw Mocheg data from download.

        Returns:
            Processed data in FMD format.
        """
        processed = []

        for item in raw_data:
            claim = item.get("question", item.get("ruling_statement", item.get("claim", "")))
            context = item.get("context", item.get("justification", ""))
            
            answer_text = item.get("answer", "")
            if answer_text.startswith("The answer is "):
                original_label = answer_text.replace("The answer is ", "").strip()
            else:
                original_label = item.get("label", item.get("ruling", ""))

            if not claim or not original_label:
                continue

            fmd_label = self.map_label(original_label)

            processed.append(
                {
                    "claim": claim,
                    "justification": context if context else claim,
                    "label": fmd_label,
                    "original_label": original_label,
                    "source": "mocheg",
                    "evidence": "",
                }
            )

        return processed

    def load_local_mocheg(self, split: str = "train", max_samples: int = None) -> List[Dict]:
        """Load Mocheg dataset from local files (skips download).

        Place your downloaded files in data/mocheg/ as:
        - mocheg_train.jsonl (or raw_train.json)
        - mocheg_val.jsonl (or raw_dev.json/raw_val.json)
        - mocheg_test.jsonl (or raw_test.json)

        Args:
            split: Dataset split ('train', 'dev', 'test').
            max_samples: Maximum number of samples to use (None = all).

        Returns:
            List of Mocheg examples.
        """
        if split == "dev":
            possible_paths = [
                os.path.join(self.output_dir, "mocheg_val.jsonl"),
                os.path.join(self.output_dir, "raw_dev.json"),
                os.path.join(self.output_dir, "raw_val.json"),
            ]
        elif split == "train":
            possible_paths = [
                os.path.join(self.output_dir, "mocheg_train.jsonl"),
                os.path.join(self.output_dir, "raw_train.json"),
            ]
        elif split == "test":
            possible_paths = [
                os.path.join(self.output_dir, "mocheg_test.jsonl"),
                os.path.join(self.output_dir, "raw_test.json"),
            ]
        else:
            possible_paths = [os.path.join(self.output_dir, f"mocheg_{split}.jsonl")]

        file_path = None
        for path in possible_paths:
            if os.path.exists(path):
                file_path = path
                break

        if not file_path:
            print(f"❌ Local file not found: {possible_paths}")
            return []

        print(f"📂 Loading local Mocheg {split} from {file_path}...")

        try:
            data = []
            is_jsonl = file_path.endswith('.jsonl')
            
            with open(file_path, "r", encoding="utf-8") as f:
                if is_jsonl:
                    for line in f:
                        line = line.strip()
                        if line:
                            try:
                                data.append(json.loads(line))
                            except json.JSONDecodeError as e:
                                print(f"⚠️  Skipping invalid JSON line: {e}")
                else:
                    data = json.load(f)
            
            print(f"✅ Loaded {len(data)} examples")

            if max_samples and len(data) > max_samples:
                print(f"🎲 Sampling {max_samples} examples from {len(data)}")
                import random
                data = random.sample(data, max_samples)

            return data

        except Exception as e:
            print(f"❌ Error loading file: {e}")
            return []

    def download_and_process_all(self, max_samples_per_split: int = None, use_local: bool = False) -> Dict[str, List[Dict]]:
        """Download and process all Mocheg splits.

        Args:
            max_samples_per_split: Max samples per split (None = all ~33k samples).
                                  Recommended: 1000 (quick test), 5000 (medium), None (full)
            use_local: If True, load from local files instead of downloading.
                      Place files in data/mocheg/ as raw_train.json, raw_dev.json, raw_test.json

        Returns:
            Dictionary with processed data for each split.
        """
        results: Dict[str, List[Dict]] = {}

        for split in ["train", "dev", "test"]:
            print("\n" + "=" * 60)
            print(f"Processing Mocheg {split} split")
            print("=" * 60)

            if use_local:
                raw_data = self.load_local_mocheg(split, max_samples=max_samples_per_split)
            else:
                raw_data = self.download_mocheg(split, max_samples=max_samples_per_split)

            if raw_data:
                processed_data = self.process_mocheg_data(raw_data)

                output_path = os.path.join(self.output_dir, f"processed_{split}.json")
                with open(output_path, "w", encoding="utf-8") as f:
                    json.dump(processed_data, f, indent=2, ensure_ascii=False)

                labels = [d["label"] for d in processed_data]
                label_dist = Counter(labels)

                print(f"\n📊 {split} Statistics:")
                print(f"   Total examples: {len(processed_data)}")
                print("   Label distribution:")
                for label, count in label_dist.items():
                    pct = count / len(processed_data) * 100
                    print(f"      {label}: {count} ({pct:.1f}%)")

                print(f"💾 Saved to: {output_path}")

                results[split] = processed_data
            else:
                print(f"⚠️  Skipping {split} due to download failure")

        return results

    def load_processed_data(self, split: str = "train") -> List[Dict]:
        """Load previously processed Mocheg data.

        Args:
            split: Dataset split to load.

        Returns:
            Processed Mocheg data.
        """
        path = os.path.join(self.output_dir, f"processed_{split}.json")

        if not os.path.exists(path):
            raise FileNotFoundError(f"Processed data not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        print(f"📚 Loaded {len(data)} examples from {path}")
        return data


def create_manual_mocheg_subset(output_dir: str = "data/mocheg") -> List[Dict]:
    """Create a small manual Mocheg-like dataset for testing."""
    print("📝 Creating manual Mocheg-like test dataset...")

    manual_data = [
        {
            "claim": "The stock market reached record highs in 2024",
            "justification": "Market indices showed significant growth throughout 2024",
            "label": "support",
            "source": "manual_mocheg",
        },
        {
            "claim": "Cryptocurrency prices will crash by 90%",
            "justification": "Experts have mixed opinions on cryptocurrency future",
            "label": "nei",
            "source": "manual_mocheg",
        },
        {
            "claim": "All banks will close by next year",
            "justification": "Banks continue to operate normally with no shutdown plans",
            "label": "refute",
            "source": "manual_mocheg",
        },
    ] * 100

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "processed_manual.json")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(manual_data, f, indent=2, ensure_ascii=False)

    print(f"✅ Created {len(manual_data)} manual examples")
    print(f"💾 Saved to: {output_path}")

    return manual_data


if __name__ == "__main__":
    print("🚀 Mocheg Dataset Processor\n")
    
    import sys
    
    # Check for --local flag
    use_local = "--local" in sys.argv
    
    if use_local:
        print("📂 LOCAL MODE: Using manually downloaded files")
        print("   Place files in data/mocheg/ as:")
        print("   - mocheg_train.jsonl")
        print("   - mocheg_val.jsonl")
        print("   - mocheg_test.jsonl\n")
        sys.argv.remove("--local")
    else:
        print("NOTE: We download ONLY lightweight JSON metadata (~5-10MB)")
        print("      NOT the full 70GB dataset with images/HTML.")
        print("      Use --local flag to skip download and use local files.\n")
    
    max_samples = None
    if len(sys.argv) > 1 and sys.argv[1].isdigit():
        max_samples = int(sys.argv[1])
    
    if max_samples:
        print(f"📊 Sampling mode: {max_samples} samples per split")
    else:
        print("📊 Full mode: Downloading all samples (~33,880 total)")
    print()

    processor = MochegProcessor()

    if not use_local:
        print("Attempting to download Mocheg dataset from GitHub...")
        print("(If this fails, we'll create a manual test dataset)\n")

    try:
        results = processor.download_and_process_all(
            max_samples_per_split=max_samples,
            use_local=use_local
        )

        if results:
            print("\n" + "=" * 60)
            print("✅ SUCCESS: Mocheg data downloaded and processed!")
            print("=" * 60)
            print("\nTotal processed examples:")
            for split, data in results.items():
                print(f"   {split}: {len(data)} examples")
        else:
            print("\n⚠️  GitHub download failed. Creating manual test dataset...")
            create_manual_mocheg_subset()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Creating manual test dataset as fallback...")
        create_manual_mocheg_subset()
