import argparse
import json
import torch
from sklearn.metrics import classification_report
from model_improved import create_tokenizer_and_model, evaluate, load_state_dict_to_model
from data_prep import load_datasets
from retrieval_utils import BM25CorpusIndex, build_corpus
from config_utils import load_model_config

# Load model configuration
config = load_model_config()

# Detect CUDA availability
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-config", default="config/model_config.json")
    args = parser.parse_args()

    # Create CrossEncoder model
    tokenizer, model = create_tokenizer_and_model()

    # Load the saved global model
    model_path = "model/global_model"
    try:
        load_state_dict_to_model(model, model_path)
        print(f"✅ Loaded global model from {model_path}")
    except Exception as e:
        print(f"❌ Could not load global model: {e}")
        return

    # Load test dataset
    datasets = load_datasets()
    test_data = datasets["global_test"].data
    
    print(f"Loaded {len(test_data)} test records.")
    if test_data:
        sample = test_data[0]
        print(f"Sample record keys: {list(sample.keys())}")
        if "label" in sample:
            print(f"Sample label: {sample['label']}")
        else:
            print("No 'label' key in sample record.")

    # Build BM25 corpus for retrieval (optional, can be None)
    corpus = build_corpus(test_data)
    bm25 = BM25CorpusIndex(corpus) if corpus else None

    # Evaluate using the NLI retrieval approach
    acc, f1, precision, recall = evaluate(model, test_data, bm25)
    
    print(f"\n✅ Final Global Model Evaluation:")
    print(f"   Accuracy: {acc:.4f}")
    print(f"   F1 Score (Macro): {f1:.4f}")
    print(f"   Precision (Macro): {precision:.4f}")
    print(f"   Recall (Macro): {recall:.4f}")
    
    # Note: Detailed classification report is already printed by evaluate() function above

    # Save results to JSON for report generation
    global_results = {
        "accuracy": acc,
        "f1": f1,
        "precision": precision,
        "recall": recall
    }
    with open("global_evaluation.json", "w") as f:
        json.dump(global_results, f, indent=2)
    print("\n💾 Global evaluation results saved to global_evaluation.json")


if __name__ == "__main__":
    main()
