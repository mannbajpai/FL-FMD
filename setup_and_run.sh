#!/bin/bash

# Script to set up and run the complete FL-FMD pipeline
# This script clones the repo, sets up environment, installs dependencies, starts services, and runs the training pipeline.

set -e  # Exit on error

REPO_URL="https://github.com/mannbajpai/FL-FMD"
PROJECT_DIR="FL-FMD"

# Step 1: Clone the repository if not already cloned
if [ ! -d "$PROJECT_DIR" ]; then
    echo "Cloning repository..."
    git clone $REPO_URL
else
    echo "Repository already cloned."
fi

cd $PROJECT_DIR

# Step 2: Create and activate virtual environment
echo "Setting up Python virtual environment..."
python3 -m venv fl_env
source fl_env/bin/activate

# Step 3: Install Python dependencies
echo "Installing Python requirements..."
pip install -r requirements.txt

# Step 4: Install IPFS if not installed
if ! command -v ipfs &> /dev/null; then
    echo "Installing IPFS..."
    wget https://dist.ipfs.tech/go-ipfs/v0.12.0/go-ipfs_v0.12.0_linux-amd64.tar.gz
    tar -xvzf go-ipfs_v0.12.0_linux-amd64.tar.gz
    cd go-ipfs
    sudo bash install.sh
    cd ..
    rm -rf go-ipfs go-ipfs_v0.12.0_linux-amd64.tar.gz
else
    echo "IPFS already installed."
fi

# Step 5: Initialize and start IPFS daemon
echo "Starting IPFS daemon..."
ipfs init || true
ipfs daemon &
IPFS_PID=$!
sleep 10  # Wait for IPFS to start

# Step 6: Install Node.js dependencies and deploy smart contract
echo "Setting up Hardhat and deploying smart contract..."
cd hardhat-project
npm install
npx hardhat run scripts/deploy.js --network localhost
cd ..

# Step 7: Run data preparation
echo "Running data preparation..."
python src/data_prep.py

# Step 8: Run federated learning
echo "Running federated learning..."
python src/fl_server.py

# Step 9: Evaluate global model
echo "Evaluating global model..."
python src/evaluate_global.py

# Step 10: Generate final report
echo "Generating final report..."
python src/generate_report.py

# Step 11: Cleanup
echo "Stopping IPFS daemon..."
kill $IPFS_PID

echo "Pipeline completed successfully! Check the generated reports and logs."