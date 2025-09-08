# Federated Learning with IPFS and Blockchain Integration

This repository implements a Federated Learning (FL) pipeline with decentralized weight sharing using IPFS and blockchain-based model hash tracking. The project demonstrates the integration of machine learning, decentralized storage, and blockchain technologies.

## Features

- **Federated Learning Pipeline**: Clients train models locally, and the server aggregates weights using Federated Averaging.
- **IPFS Integration**: Decentralized storage for model weights, enabling efficient and secure sharing.
- **Blockchain Integration**: Smart contract for tracking model hashes and measuring gas costs.
- **Evaluation Metrics**: Comprehensive metrics including accuracy, F1-score, precision, recall, and loss.
- **Final Report Generation**: Automated report summarizing FL metrics, IPFS performance, and blockchain gas costs.

## Project Structure

```
FL-FMD/
├── config/                # Configuration files for model and server
├── data/                  # Raw and processed datasets
├── hardhat-project/       # Blockchain smart contract and deployment scripts
├── model/                 # Saved global model weights
├── scripts/               # Shell scripts for deployment and execution
├── src/                   # Source code for FL pipeline
│   ├── data_prep.py       # Data preprocessing and splitting
│   ├── evaluate_global.py # Global model evaluation
│   ├── fl_client.py       # Client-side training and IPFS upload
│   ├── fl_server.py       # Server-side aggregation and evaluation
│   ├── generate_report.py # Final report generation
│   ├── ipfs_utils.py      # IPFS upload/download utilities
│   ├── model.py           # Model definition and evaluation logic
├── requirements.txt       # Python dependencies
├── README.md              # Project documentation
└── .gitignore             # Git ignore rules
```

## Setup Instructions

### Prerequisites
- Python 3.10+
- Node.js and npm
- IPFS daemon installed locally

### Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/FL-FMD.git
   cd FL-FMD
   ```
2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Install Node.js dependencies:
   ```bash
   cd hardhat-project
   npm install
   ```

## Usage

### 1. Data Preparation
Prepare the dataset by splitting it into train/test sets for clients:
```bash
python src/data_prep.py
```

### 2. Deploy Smart Contract
Deploy the blockchain smart contract:
```bash
cd hardhat-project
npx hardhat run scripts/deploy.js --network localhost
```

### 3. Run Federated Learning
Start the FL server to train and aggregate models:
```bash
python src/fl_server.py
```

### 4. Evaluate Global Model
Evaluate the final global model on the test set:
```bash
python src/evaluate_global.py
```

### 5. Generate Final Report
Generate a comprehensive report:
```bash
python src/generate_report.py
```

## Results
- **Federated Learning Metrics**: Accuracy, F1-score, precision, recall, and loss for each round.
- **IPFS Performance**: Upload/download times for model weights.
- **Blockchain Metrics**: Gas costs for submitting and retrieving model hashes.

## License
This project is licensed under the MIT License.
