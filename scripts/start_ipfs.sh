#!/bin/bash

# Script to start IPFS daemon locally
# Ensure IPFS is installed: https://docs.ipfs.tech/install/

echo "Starting IPFS daemon..."

# Check if IPFS is installed
if ! command -v ipfs &> /dev/null; then
    echo "IPFS is not installed. Please install it from https://docs.ipfs.tech/install/"
    exit 1
fi

# Initialize IPFS if not already done
if [ ! -d ~/.ipfs ]; then
    echo "Initializing IPFS..."
    ipfs init
fi

# Start the daemon
ipfs daemon

echo "IPFS daemon started."
