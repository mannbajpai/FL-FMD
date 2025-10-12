# Federated Learning with IPFS and Blockchain Integration

## Task Description
In the financial sector, the accuracy of information is crucial for the integrity of decisions, market operation, risk management, compliance, and trust establishment. However, the proliferation of digital media has escalated the spread of financial misinformation. Such misinformation, including deceptive investment propositions and biased news articles, can manipulate market prices and influence economic sentiment, presenting substantial risks. The advent of LLMs in finance has introduced transformative potential for analysis [1], prediction [2], and decision-making [3]. In this challenge, participants are expected to engineer LLMs capable of not only identifying fraudulent financial content but also generating clear, concise explanations that elucidate the reasoning behind the classification by leveraging claims and contextual information. This requirement for explanation generation is crucial, as it adds an additional layer of transparency and trust in the AI's decision-making process, enhancing the model's utility for investors, regulatory bodies, and the broader financial community.

The goal of this challenge is to create a specialized LLM that excels in pinpointing financial misinformation and articulating its findings. By incorporating explanations, the model not only identifies misinformation but also educates users about the nature of the misinformation, leveraging a wide array of financial domain features such as income, finance, economics, and budget. This approach aims to fortify the model's effectiveness and contribute to a more transparent, accountable, and stable financial environment. The ability to detect and provide explanations for fake financial news is vital for safeguarding investors and diminishing adverse effects on financial markets, thereby promoting a well-informed and resilient financial ecosystem.

### Task
This task tests the ability of LLM to verify financial misinformation while generating plausible explanations. Participants need to develop or adapt LLMs to identify financial claims ('True'/'False'/'Not Enough Information') and give explanations for their decision according to the related information, following the designed prompt template of the query.

The following template is an example of constructing the instruction tuning data to support the training and evaluation of LLMs [4]. Also, participants can adjust the template to make full use of all information.

Task: [task prompt]. Claim: [claim]. Context: [context]. Prediction: [output1]. Explanation: [output2]

[task prompt] denotes the instruction for the task (e.g. Please determine whether the claim is True, False, or Not Enough Information based on contextual information, and provide an appropriate explanation.). [claim] and [context] are the claim text and contextualization content from the raw data respectively. [output1] and [output2] are the output from LLM.

### Dataset
The task leverages the FIN-FACT [5] dataset, a comprehensive collection of financial claims categorized into areas like Income, Finance, Economy, Budget, Taxes, and Debt. The claim label categorizes claims as 'True', 'False', and 'NEI (Not Enough Information)'. The dataset contains the following information.

- 'claim': represents the core assertion.
- 'posted date': temporal information.
- 'sci-digest': claim summaries
- 'justification': justification offers insights into their accuracy to further contextualize claims.
- 'image link': Visual information.
- 'Issues': highlight complexities within claims.
- 'evidence': supporting information, which serves as the ground truth of explanations.

This repository implements a Federated Learning (FL) pipeline with decentralized weight sharing using IPFS and blockchain-based model hash tracking. The project demonstrates the integration of machine learning, decentralized storage, and blockchain technologies.

## Features

- **Federated Learning Pipeline**: Clients train models locally, and the server aggregates weights using Federated Averaging.
- **IPFS Integration**: Decentralized storage for model weights, enabling efficient and secure sharing.
- **Blockchain Integration**: Smart contract for tracking model hashes and measuring gas costs.
- **Evaluation Metrics**: Comprehensive metrics including accuracy, F1-score, precision, recall, and loss.
- **Final Report Generation**: Automated report summarizing FL metrics, IPFS performance, and blockchain gas costs.

## Architecture Overview

The following diagram illustrates the high-level architecture of the Federated Learning (FL) system integrated with IPFS and Blockchain for Financial Misinformation Detection (FMD) using BERT models.

![FL + Blockchain + BERT Architecture for FMD](architecture.png)

*Figure 1: Architecture Diagram showing clients training BERT models locally, server aggregating weights via Federated Averaging, IPFS for decentralized storage, and Blockchain for hash tracking and gas cost measurement. Data flows from raw datasets through preprocessing, local training, secure sharing, and global evaluation.*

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

### Federated Learning Metrics
The federated learning process ran for 3 rounds with 2 clients. Below are the key metrics for each round:

- **Round 1**:
  - Client 1: Accuracy: 0.481, F1-Score: 0.362, Precision: 0.337, Recall: 0.426, Loss: 1.019
  - Client 2: Accuracy: 0.548, F1-Score: 0.391, Precision: 0.402, Recall: 0.440, Loss: 0.960
  - IPFS Download Times: Client 1: 0.374s, Client 2: 0.102s

- **Round 2**:
  - Client 1: Accuracy: 0.591, F1-Score: 0.423, Precision: 0.395, Recall: 0.463, Loss: 0.953
  - Client 2: Accuracy: 0.561, F1-Score: 0.416, Precision: 0.376, Recall: 0.472, Loss: 0.973
  - IPFS Download Times: Client 1: 0.140s, Client 2: 0.149s

- **Round 3**:
  - Client 1: Accuracy: 0.613, F1-Score: 0.443, Precision: 0.427, Recall: 0.487, Loss: 0.906
  - Client 2: Accuracy: 0.694, F1-Score: 0.492, Precision: 0.478, Recall: 0.528, Loss: 0.838
  - IPFS Download Times: Client 1: 0.147s, Client 2: 0.125s

### Global Model Evaluation
After federated learning, the global model was evaluated on the test set with the following results:
- **Accuracy**: 0.297
- **F1-Score (Macro)**: 0.287
- **Precision (Macro)**: 0.278
- **Recall (Macro)**: 0.463
- **Loss**: 1.329

#### Classification Report (Macro Averages):
- **Support**: Precision: 0.671, Recall: 0.523, F1-Score: 0.587
- **Refute**: Precision: 0.163, Recall: 0.867, F1-Score: 0.275
- **NEI (Not Enough Information)**: Precision: 0.000, Recall: 0.000, F1-Score: 0.000

### IPFS Performance
- Average IPFS download times for model weights across rounds: ~0.1-0.4 seconds per client.
- Upload times for client weights to IPFS were also efficient, contributing to low latency in the federated learning process.

### Blockchain Metrics
- Gas costs for submitting and retrieving model hashes (to be measured during smart contract interactions).

## License
This project is licensed under the MIT License.
