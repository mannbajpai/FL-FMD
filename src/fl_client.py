import torch
from torch import nn, optim
from tqdm import tqdm
from torch.utils.data import DataLoader

# Import dataset prep
from data_prep import load_datasets, prepare_nli_pairs
from ipfs_utils import upload_weights_to_ipfs
from config_utils import load_model_config
from model_improved import create_tokenizer_and_model, train_one_epoch_nli_weighted, evaluate, save_state_dict
from retrieval_utils import BM25CorpusIndex, build_corpus
from web3_utils import connect, load_contract, submit_model_hash


# Simple CrossEncoder wrapper for FL (but we use CrossEncoder directly)
# Removed SimpleClassifier, using CrossEncoder from sentence-transformers

# Load model configuration
config = load_model_config()

def run_client(client_id, base_model=None, epochs=1, lr=1e-4, account=None, use_augmented=False):
    """
    Train FL client with optional augmented data
    
    Args:
        client_id: Client identifier (1 or 2)
        base_model: Pre-trained model to fine-tune
        epochs: Number of training epochs
        lr: Learning rate
        account: Blockchain account for transactions
        use_augmented: If True, use merged augmented data instead of original
    """
    # Load preprocessed datasets
    if use_augmented:
        print(f"📊 Loading augmented data for Client {client_id}...")
        import json
        import os
        
        # Priority order: Full LLM > Limited LLM > Full augmented > old merged
        paths_to_try = [
            f"data/merged/client{client_id}_train_full_llm.json",
            f"data/merged/client{client_id}_train_limited_llm.json",
            f"data/merged/client{client_id}_train_full_augmented.json",
            f"data/merged/client{client_id}_train_augmented.json",
            f"data/merged/client{client_id}_train_merged.json",
        ]
        
        train_data = None
        for augmented_path in paths_to_try:
            if os.path.exists(augmented_path):
                print(f"✅ Using augmented data: {augmented_path}")
                with open(augmented_path, 'r', encoding='utf-8') as f:
                    train_data = json.load(f)
                break
        
        if train_data is None:
            raise FileNotFoundError(f"No augmented data found for client {client_id}")
            
        # Load validation data (still use original)
        datasets = load_datasets()
        if client_id == 1:
            val_data = datasets["client1_test"].data
        elif client_id == 2:
            val_data = datasets["client2_test"].data
        else:
            raise ValueError("Invalid client_id. Must be 1 or 2.")
    
    if not use_augmented:
        # Use original preprocessed datasets
        datasets = load_datasets()

        if client_id == 1:
            train_data = datasets["client1_train"].data  # Get raw data for NLI pairs
            val_data = datasets["client1_test"].data
        elif client_id == 2:
            train_data = datasets["client2_train"].data
            val_data = datasets["client2_test"].data
        else:
            raise ValueError("Invalid client_id. Must be 1 or 2.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Use CrossEncoder
    if base_model is None:
        tokenizer, model = create_tokenizer_and_model()
    else:
        model = base_model  # Assume it's already a CrossEncoder

    print(f"\n🚀 Starting training on Client {client_id} with {len(train_data)} train samples and {len(val_data)} val samples")

    # Prepare NLI pairs for training with balanced data
    train_pairs = prepare_nli_pairs(train_data, max_pairs_per_sample=1, balance_data=True)
    if not train_pairs:
        print("No training pairs generated!")
        return None

    from torch.utils.data import DataLoader
    train_loader = DataLoader(train_pairs, batch_size=config.get("batch_size", 16), shuffle=True)

    for epoch in range(epochs):
        train_loss = train_one_epoch_nli_weighted(model, train_loader, train_data, lr=lr)
        # For evaluation, evaluate returns (acc, f1, prec, rec)
        val_acc, val_f1, val_prec, val_rec = evaluate(model, val_data)
        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | "
              f"Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")

    # Save model temporarily for IPFS upload
    import tempfile
    import os
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = os.path.join(tmpdir, "model")
        save_state_dict(model, model_path)
        # For IPFS, we need to save the model files
        # But CrossEncoder save creates a directory, so we need to zip or something
        # For simplicity, save state_dict as pickle or something
        # Actually, let's modify to save the model directory
        ipfs_hash, upload_time = upload_weights_to_ipfs(model_path, client_id, is_dir=True)

    print(f"Client {client_id} model uploaded to IPFS: {ipfs_hash} (Upload time: {upload_time:.4f}s)")

    # Submit IPFS hash to blockchain for audit trail
    if account:
        try:
            w3 = connect()
            contract = load_contract(w3)
            receipt = submit_model_hash(contract, w3, ipfs_hash, account)
            print(f"✅ Client {client_id} model hash submitted to blockchain. Tx: {receipt.transactionHash.hex()}")
        except Exception as e:
            print(f"⚠️  Failed to submit hash to blockchain: {e}")
    else:
        print(f"⚠️  No account provided for Client {client_id}, skipping blockchain submission.")

    return ipfs_hash
