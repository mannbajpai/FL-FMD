import torch
from transformers import AutoModel
from fl_client import run_client
from ipfs_utils import download_weights_from_ipfs
import os
import json
from config_utils import load_model_config
from model_improved import create_tokenizer_and_model, evaluate, load_state_dict_to_model
from data_prep import load_datasets
from retrieval_utils import BM25CorpusIndex, build_corpus
from web3_utils import connect, load_contract, get_model_hash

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


def main(epochs=1, rounds=2, save_path="model/global_model", use_augmented=False):
    """
    Run federated learning server
    
    Args:
        epochs: Number of epochs per client per round
        rounds: Number of FL rounds
        save_path: Path to save global model
        use_augmented: If True, clients use augmented data
    """
    # Ensure save_path is treated as a directory
    if os.path.exists(save_path) and os.path.isfile(save_path):
        print(f"Removing existing file at {save_path} to allow directory creation")
        os.remove(save_path)
    # Also check for old .pth file
    if os.path.exists(save_path + ".pth") and os.path.isfile(save_path + ".pth"):
         os.remove(save_path + ".pth")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Check if contract is deployed (deploy_info.json is in the root directory)
    # __file__ is in src/, so go up one level to root
    deploy_info_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "deploy_info.json")
    if not os.path.exists(deploy_info_path):
        print(f"⚠️  deploy_info.json not found at {deploy_info_path}. Skipping blockchain integration.")
        contract = None
        client_accounts = [None, None]
    else:
        # Connect to blockchain and load contract
        try:
            w3 = connect()
            contract = load_contract(w3, deploy_info_path)
            accounts = w3.eth.accounts
            client_accounts = [accounts[1], accounts[2]]  # Assuming Hardhat default accounts
            print("🔗 Connected to blockchain. Client accounts:", client_accounts)
        except Exception as e:
            print(f"⚠️  Blockchain connection failed: {e}. Proceeding without blockchain integration.")
            contract = None
            client_accounts = [None, None]

    # Use CrossEncoder
    tokenizer, global_model = create_tokenizer_and_model()

    print("\n🌍 Starting Federated Learning Server")

    # Load preprocessed datasets
    datasets = load_datasets()
    client1_test_data = datasets["client1_test"].data
    client2_test_data = datasets["client2_test"].data

    # Build BM25 corpus from all training data for retrieval
    all_train_data = datasets["client1_train"].data + datasets["client2_train"].data
    corpus = build_corpus(all_train_data)
    bm25 = BM25CorpusIndex(corpus) if corpus else None

    metrics = []

    for rnd in range(1, rounds + 1):
        print(f"\n================ Round {rnd}/{rounds} ================")

        # --- Step 1: Dispatch to clients (train and submit to blockchain) ---
        ipfs_hash1 = run_client(client_id=1, base_model=global_model, epochs=epochs, account=client_accounts[0], use_augmented=use_augmented)
        ipfs_hash2 = run_client(client_id=2, base_model=global_model, epochs=epochs, account=client_accounts[1], use_augmented=use_augmented)

        # --- Step 2: Verify hashes from blockchain (for audit trail) ---
        if contract:
            try:
                blockchain_hash1 = get_model_hash(contract, client_accounts[0])
                blockchain_hash2 = get_model_hash(contract, client_accounts[1])
                if blockchain_hash1 != ipfs_hash1 or blockchain_hash2 != ipfs_hash2:
                    print(f"⚠️  Hash mismatch! IPFS: {ipfs_hash1}, Blockchain: {blockchain_hash1}")
                else:
                    print("✅ Hashes verified on blockchain.")
            except Exception as e:
                print(f"⚠️  Failed to verify hashes on blockchain: {e}")

        # --- Step 3: Pull models from IPFS ---
        model_path1, download_time1 = download_weights_from_ipfs(ipfs_hash1, is_dir=True)
        model_path2, download_time2 = download_weights_from_ipfs(ipfs_hash2, is_dir=True)

        # Load models
        _, client_model1 = create_tokenizer_and_model()
        load_state_dict_to_model(client_model1, model_path1)
        _, client_model2 = create_tokenizer_and_model()
        load_state_dict_to_model(client_model2, model_path2)

        # --- Step 4: Aggregate (for simplicity, use model1 as global, or average weights) ---
        # For CrossEncoder, averaging state_dict
        state1 = client_model1.model.state_dict()
        state2 = client_model2.model.state_dict()
        avg_state = {}
        for key in state1:
            if key in state2:
                avg_state[key] = (state1[key] + state2[key]) / 2.0
            else:
                avg_state[key] = state1[key]
        global_model.model.load_state_dict(avg_state)

        # --- Step 6: Evaluate on client test data ---
        client1_acc, client1_f1, client1_prec, client1_rec = evaluate(global_model, client1_test_data, bm25)
        client2_acc, client2_f1, client2_prec, client2_rec = evaluate(global_model, client2_test_data, bm25)
        print(f"✅ Round {rnd} aggregation complete.")
        print(f"  Client1 Test - Acc: {client1_acc:.4f}, F1: {client1_f1:.4f}, Prec: {client1_prec:.4f}, Rec: {client1_rec:.4f}")
        print(f"  Client2 Test - Acc: {client2_acc:.4f}, F1: {client2_f1:.4f}, Prec: {client2_prec:.4f}, Rec: {client2_rec:.4f}")
        print(f"  IPFS Download Times - Client1: {download_time1:.4f}s, Client2: {download_time2:.4f}s")

        # Collect metrics
        round_metrics = {
            "round": rnd,
            "client1": {
                "accuracy": client1_acc,
                "f1": client1_f1,
                "precision": client1_prec,
                "recall": client1_rec,
                "ipfs_download_time": download_time1
            },
            "client2": {
                "accuracy": client2_acc,
                "f1": client2_f1,
                "precision": client2_prec,
                "recall": client2_rec,
                "ipfs_download_time": download_time2
            }
        }
        metrics.append(round_metrics)

    # --- Save global model ---
    from model import save_state_dict
    save_state_dict(global_model, save_path)
    print(f"\n💾 Global model saved at {save_path}")

    # Save metrics to JSON
    with open("fl_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("📊 Metrics saved to fl_metrics.json")


if __name__ == "__main__":
    import sys
    
    # Check for augmented data flag
    use_augmented = '--augmented' in sys.argv or '--use-augmented' in sys.argv
    
    if use_augmented:
        print("🚀 Running FL with AUGMENTED DATA")
        print("=" * 70)
    else:
        print("🚀 Running FL with ORIGINAL DATA")
        print("=" * 70)
    
    # Reduced to 1 epoch, 3 rounds to prevent overfitting
    # Best performance was at Round 1, Epoch 1 with 65.96% val accuracy
    main(epochs=1, rounds=3, use_augmented=use_augmented)
