"""
web3_utils.py
Helpers to connect to Hardhat JSON-RPC and interact with the deployed FLContract.
"""
import json
from web3 import Web3

def connect(rpc_url="http://127.0.0.1:8545"):
    w3 = Web3(Web3.HTTPProvider(rpc_url))
    if not w3.is_connected():
        raise RuntimeError(f"Web3 not connected to {rpc_url}")
    return w3

def load_contract(w3, deploy_info_path=None):
    if deploy_info_path is None:
        # Default path: go from src/ to root/
        import os
        deploy_info_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "deploy_info.json")
    
    with open(deploy_info_path, "r") as f:
        deploy = json.load(f)
    address = deploy["address"]
    abi = deploy["abi"]
    contract = w3.eth.contract(address=address, abi=abi)
    return contract

def submit_model_hash(contract, w3, ipfs_hash, account, private_key=None):
    """
    Submit ipfs_hash string to the contract from account.
    If private_key is None, assume the node (Hardhat) accepts eth_sendTransaction from unlocked accounts.
    Otherwise sign locally and send_raw_transaction.
    """
    if private_key:
        # Build and sign transaction
        nonce = w3.eth.get_transaction_count(account)
        tx = contract.functions.submitModelHash(ipfs_hash).buildTransaction({
            "from": account,
            "nonce": nonce,
            "gas": 200000,
            "gasPrice": w3.toWei("1", "gwei")
        })
        signed = w3.eth.account.sign_transaction(tx, private_key)
        tx_hash = w3.eth.send_raw_transaction(signed.rawTransaction)
    else:
        # Node must accept eth_sendTransaction with unlocked account (Hardhat usually does)
        tx_hash = contract.functions.submitModelHash(ipfs_hash).transact({"from": account})
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash)
    return receipt

def get_model_hash(contract, client_address):
    """
    Read the stored IPFS hash for client_address
    """
    return contract.functions.getModelHash(client_address).call()
