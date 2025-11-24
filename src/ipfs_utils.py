"""
ipfs_utils.py
Helpers to connect to a local IPFS daemon and upload/download files.
Requires ipfshttpclient package.
"""
import time
# IPFS weight sharing utilities
import torch
import json
from pathlib import Path
import ipfshttpclient
import os

# Detect CUDA availability
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def upload_weights_to_ipfs(weights, client_id, is_dir=False, ipfs_api_url="http://127.0.0.1:5001/api/v0/add"):
    """Save weights to a temp file/directory and upload to IPFS. Returns IPFS hash and upload time."""
    import shutil
    if is_dir:
        # For directories (like CrossEncoder models)
        temp_path = Path(f"client_{client_id}_model")
        if os.path.exists(temp_path):
            shutil.rmtree(temp_path)
        shutil.copytree(weights, temp_path)
    else:
        # For state_dict
        temp_path = Path(f"client_{client_id}_weights.pth")
        torch.save(weights, temp_path)
    
    start_time = time.time()
    try:
        client = connect()
        # recursive=True handles directories
        res = client.add(str(temp_path), recursive=True)
        if isinstance(res, list):
            # The last element is usually the root directory
            ipfs_hash = res[-1]["Hash"]
        else:
            ipfs_hash = res["Hash"]
    except Exception as e:
        print(f"IPFS upload failed: {e}")
        raise e
    
    upload_time = time.time() - start_time
    if is_dir:
        shutil.rmtree(temp_path)
    else:
        temp_path.unlink()
    
    return ipfs_hash, upload_time

def download_weights_from_ipfs(ipfs_hash, is_dir=False, ipfs_gateway_url="http://127.0.0.1:8080/ipfs/"):
    """Download weights/model from local IPFS gateway using hash. Returns weights/model path and download time."""
    start_time = time.time()
    
    if is_dir:
        # For directories, use ipfshttpclient to download the full directory structure
        try:
            client = connect()
            # Download to current directory, folder name will be the hash
            target_path = get_file(client, ipfs_hash, out_dir=".")
            download_time = time.time() - start_time
            return target_path, download_time
        except Exception as e:
            print(f"Error downloading directory from IPFS: {e}")
            raise e
    else:
        # For single files (state_dict), use gateway or client
        url = ipfs_gateway_url + ipfs_hash
        import requests
        response = requests.get(url)
        download_time = time.time() - start_time
        if response.status_code != 200:
            print(f"Error downloading from IPFS: HTTP {response.status_code}\nResponse: {response.text}")
            raise RuntimeError(f"Failed to download from IPFS: {url}")

        temp_path = Path(f"temp_{ipfs_hash}.pth")
        with open(temp_path, "wb") as f:
            f.write(response.content)
        try:
            weights = torch.load(temp_path, map_location=device, weights_only=False)
        except Exception as e:
            print(f"Error loading weights from file: {temp_path}\nException: {e}")
            with open(temp_path, "r", encoding="utf-8", errors="ignore") as f:
                print(f.read()[:500])  # Print first 500 chars for debugging
            temp_path.unlink()
            raise
        temp_path.unlink()
        return weights, download_time

def connect(addr="/ip4/127.0.0.1/tcp/5001/http"):
    """
    Connect to local IPFS API. Default address works for a standard local ipfs daemon.
    """
    client = ipfshttpclient.connect(addr)
    return client

def add_file(client, path):
    """
    Add a file to IPFS and return the CID (Hash).
    """
    res = client.add(path)
    # ipfshttpclient returns dict or list; handle both
    if isinstance(res, dict) and "Hash" in res:
        return res["Hash"]
    if isinstance(res, list):
        return res[-1]["Hash"]
    raise RuntimeError("Unexpected ipfs add result: {}".format(res))

def get_file(client, cid, out_dir="./ipfs_downloads"):
    """
    Download CID contents to out_dir/CID/... using ipfs client.get.
    Returns the path where the data was written.
    """
    os.makedirs(out_dir, exist_ok=True)
    # ipfshttpclient.get writes files into the target directory
    target_path = os.path.join(out_dir, cid)
    client.get(cid, target=out_dir)
    return target_path
