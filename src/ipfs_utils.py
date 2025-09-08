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

def upload_weights_to_ipfs(weights, client_id, ipfs_api_url="http://127.0.0.1:5001/api/v0/add"):
    """Save weights to a temp file and upload to IPFS. Returns IPFS hash and upload time."""
    temp_path = Path(f"client_{client_id}_weights.pth")
    torch.save(weights, temp_path)
    import requests
    start_time = time.time()
    with open(temp_path, "rb") as f:
        response = requests.post(ipfs_api_url, files={"file": f})
    upload_time = time.time() - start_time
    temp_path.unlink()  # remove temp file
    ipfs_hash = response.json()["Hash"]
    return ipfs_hash, upload_time

def download_weights_from_ipfs(ipfs_hash, ipfs_gateway_url="http://127.0.0.1:8080/ipfs/"):
    """Download weights from local IPFS gateway using hash. Returns weights and download time."""
    url = ipfs_gateway_url + ipfs_hash
    import requests
    start_time = time.time()
    response = requests.get(url)
    download_time = time.time() - start_time
    if response.status_code != 200:
        print(f"Error downloading from IPFS: HTTP {response.status_code}\nResponse: {response.text}")
        raise RuntimeError(f"Failed to download weights from IPFS: {url}")
    temp_path = Path(f"temp_{ipfs_hash}.pth")
    with open(temp_path, "wb") as f:
        f.write(response.content)
    try:
        weights = torch.load(temp_path, map_location="cpu", weights_only=False)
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
