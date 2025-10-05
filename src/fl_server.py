import torch
from transformers import AutoModel
from fl_client import run_client, SimpleClassifier, evaluate
from ipfs_utils import download_weights_from_ipfs
import os
import json
from config_utils import load_model_config
from model import create_tokenizer_and_model
from data_prep import load_datasets
from torch.utils.data import DataLoader

# Load model configuration
config = load_model_config()

# ---------- Federated Averaging ----------
def federated_average(weights_list):
    """Average model weights from multiple clients."""
    avg_weights = {}
    for key in weights_list[0].keys():
        avg_weights[key] = torch.mean(
            torch.stack([w[key].float() for w in weights_list]), dim=0
        )
    return avg_weights


def main(epochs=1, rounds=2, save_path="model/global_model.pth"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Use the centralized configuration for model initialization
    _, base_model = create_tokenizer_and_model()

    # Initialize global model wrapper
    global_model = SimpleClassifier(base_model)

    print("\n🌍 Starting Federated Learning Server")

    # Load preprocessed datasets
    datasets = load_datasets()
    client1_test_loader = DataLoader(datasets["client1_test"], batch_size=config.get("batch_size"))
    client2_test_loader = DataLoader(datasets["client2_test"], batch_size=config.get("batch_size"))

    metrics = []

    for rnd in range(1, rounds + 1):
        print(f"\n================ Round {rnd}/{rounds} ================")

        # --- Step 1: Dispatch to clients (get IPFS hashes) ---
        ipfs_hash1 = run_client(client_id=1, base_model=base_model, epochs=epochs)
        ipfs_hash2 = run_client(client_id=2, base_model=base_model, epochs=epochs)

        # --- Step 2: Pull weights from IPFS ---
        weights_client1, download_time1 = download_weights_from_ipfs(ipfs_hash1)
        weights_client2, download_time2 = download_weights_from_ipfs(ipfs_hash2)

        # --- Step 3: Aggregate ---
        new_global_weights = federated_average([weights_client1, weights_client2])

        # --- Step 4: Update global model ---
        global_model.load_state_dict(new_global_weights)

        # --- Step 5: Evaluate on client test data ---
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        global_model.to(device)
        criterion = torch.nn.CrossEntropyLoss()
        client1_loss, client1_acc, client1_f1, client1_prec, client1_rec = evaluate(global_model, client1_test_loader, criterion, device)
        client2_loss, client2_acc, client2_f1, client2_prec, client2_rec = evaluate(global_model, client2_test_loader, criterion, device)
        print(f"✅ Round {rnd} aggregation complete.")
        print(f"  Client1 Test - Loss: {client1_loss:.4f}, Acc: {client1_acc:.4f}, F1: {client1_f1:.4f}, Prec: {client1_prec:.4f}, Rec: {client1_rec:.4f}")
        print(f"  Client2 Test - Loss: {client2_loss:.4f}, Acc: {client2_acc:.4f}, F1: {client2_f1:.4f}, Prec: {client2_prec:.4f}, Rec: {client2_rec:.4f}")
        print(f"  IPFS Download Times - Client1: {download_time1:.4f}s, Client2: {download_time2:.4f}s")

        # Collect metrics
        round_metrics = {
            "round": rnd,
            "client1": {
                "loss": client1_loss,
                "accuracy": client1_acc,
                "f1": client1_f1,
                "precision": client1_prec,
                "recall": client1_rec,
                "ipfs_download_time": download_time1
            },
            "client2": {
                "loss": client2_loss,
                "accuracy": client2_acc,
                "f1": client2_f1,
                "precision": client2_prec,
                "recall": client2_rec,
                "ipfs_download_time": download_time2
            }
        }
        metrics.append(round_metrics)

    # --- Save global model ---
    torch.save(global_model.state_dict(), save_path)
    print(f"\n💾 Global model saved at {save_path}")

    # Save metrics to JSON
    with open("fl_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("📊 Metrics saved to fl_metrics.json")


if __name__ == "__main__":
    main(epochs=1, rounds=3)  # default: 3 FL rounds
