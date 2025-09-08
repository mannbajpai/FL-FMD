import argparse
import json
import torch
from sklearn.metrics import classification_report
from model import create_tokenizer_and_model, FMDataset, evaluate
from fl_client import SimpleClassifier
from torch.utils.data import DataLoader

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-config", default="config/model_config.json")
    args = parser.parse_args()

    with open(args.model_config) as f:
        mcfg = json.load(f)

    # Create tokenizer + base model
    tokenizer, base_model = create_tokenizer_and_model(
        model_name=mcfg.get("model_name", "prajjwal1/bert-tiny"),
        num_labels=mcfg.get("num_labels", 3),
    )

    # Wrap with SimpleClassifier (same as training)
    model = SimpleClassifier(base_model, num_labels=mcfg.get("num_labels", 3))

    try:
        model.load_state_dict(torch.load("model/global_model.pth", map_location="cpu"))
    except Exception as e:
        print("❌ Could not load global model:", e)
        return

    # Load test dataset
    with open("data/global_test.json", "r", encoding="utf-8") as f:
        records = json.load(f)

    print(f"Loaded {len(records)} test records.")
    if records:
        sample = records[0]
        print(f"Sample record keys: {list(sample.keys())}")
        if "label" in sample:
            print(f"Sample label: {sample['label']}")
        else:
            print("No 'label' key in sample record.")

    ds = FMDataset(records, tokenizer, max_length=mcfg.get("max_length", 128))
    dl = DataLoader(ds, batch_size=mcfg.get("batch_size", 8))

    print(f"Dataset size: {len(ds)}, DataLoader batches: {len(dl)}")

    loss, acc, f1, precision, recall, trues, preds = evaluate(model, dl)
    print(f"✅ Final Global Model Evaluation:")
    print(f"   Loss: {loss:.4f}")
    print(f"   Accuracy: {acc:.4f}")
    print(f"   F1 Score (Macro): {f1:.4f}")
    print(f"   Precision (Macro): {precision:.4f}")
    print(f"   Recall (Macro): {recall:.4f}")
    print("\n📊 Classification Report:")
    print(classification_report(trues, preds, target_names=['support', 'refute', 'nei']))

    # Save results to JSON for report generation
    global_results = {
        "loss": loss,
        "accuracy": acc,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "classification_report": classification_report(trues, preds, target_names=['support', 'refute', 'nei'], output_dict=True)
    }
    with open("global_evaluation.json", "w") as f:
        json.dump(global_results, f, indent=2)
    print("\n💾 Global evaluation results saved to global_evaluation.json")


if __name__ == "__main__":
    main()
