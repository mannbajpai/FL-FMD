# File Cleanup Plan - Keep vs Remove

## 📋 Files to KEEP (Essential for Research & Production)

### Core Training & Evaluation
- ✅ `src/fl_server.py` - FL server (main training pipeline)
- ✅ `src/fl_client.py` - FL client training logic
- ✅ `src/model.py` - CrossEncoder model definition
- ✅ `src/evaluate_global.py` - Global model evaluation
- ✅ `src/data_prep.py` - Data preprocessing

### Data Augmentation Pipeline
- ✅ `src/mocheg_processor.py` - Mocheg processing + label normalization
- ✅ `src/merge_and_augment.py` - Dataset merging + 5× oversampling
- ✅ `generate_mocheg_evidence.py` - LLM evidence generation (KEEP for completion)

### Infrastructure
- ✅ `src/ipfs_utils.py` - IPFS integration
- ✅ `src/web3_utils.py` - Blockchain integration
- ✅ `src/config_utils.py` - Configuration loading

### Blockchain
- ✅ `hardhat-project/*` - All smart contract files (required for FL pipeline)

### Configuration
- ✅ `config/model_config.json` - Model hyperparameters
- ✅ `config/nli_config.json` - NLI baseline config
- ✅ `config/server_config.json` - FL server settings
- ✅ `requirements.txt` - Python dependencies
- ✅ `Dockerfile` - Container setup

### Data (Final Augmented)
- ✅ `data/raw/train.json` - Original FMD training
- ✅ `data/raw/test.json` - Original FMD test
- ✅ `data/mocheg/*.jsonl` - Mocheg JSONL files
- ✅ `data/mocheg/processed_*.json` - Processed Mocheg data
- ✅ `data/merged/augmented_train.json` - **14,756 samples** (MAIN CORPUS)
- ✅ `data/merged/client1_train_full_augmented.json` - 7,378 samples
- ✅ `data/merged/client2_train_full_augmented.json` - 7,378 samples

### Models
- ✅ `model/global_model/` - Final trained model weights

### Documentation (Research Paper)
- ✅ `RESEARCH_DOCUMENTATION.md` - **Complete baselines, experiments, results**
- ✅ `EXPERIMENTS.md` - Detailed experiment log
- ✅ `ROADMAP_TO_84_PERCENT.md` - Path to target performance
- ✅ `README.md` - Main project documentation

### Metrics & Results
- ✅ `fl_metrics.json` - FL training metrics
- ✅ `global_evaluation.json` - Final evaluation results
- ✅ `gas_costs.json` - Blockchain gas costs
- ✅ `deploy_info.json` - Smart contract deployment

---

## 🗑️ Files to REMOVE/ARCHIVE (Experimental/Obsolete)

### Obsolete Experimental Files
- ❌ `src/model_improved.py` - Old class weighting experiment (superseded by fl_client.py)
- ❌ `src/nli_retrieval_baseline.py` - Baseline only (not used in FL pipeline)
- ❌ `src/simple_augmentation.py` - Simple augmentation (superseded by merge_and_augment.py)
- ❌ `src/llm_evidence_augmentation.py` - Old version (superseded by generate_mocheg_evidence.py)
- ❌ `src/data_augmentation_pipeline.py` - Old pipeline (not used)
- ❌ `src/data_merger.py` - Old merger (replaced by merge_and_augment.py)
- ❌ `src/evidence_generator.py` - Old FAISS-based generator (not used)
- ❌ `src/retrieval_utils.py` - Old retrieval utils (not used)

### Old Augmentation Data (Experimental)
- ❌ `data/merged/client1_train_limited_llm.json` - 500 samples (limited test, keep for comparison)
- ❌ `data/merged/client2_train_limited_llm.json` - 500 samples (limited test, keep for comparison)
- ❌ `data/merged/augmented_train_with_evidence_1000.json` - Test run (archive)
- ❌ `data/merged/augmented_train_with_evidence_test.json` - Test run (archive)
- ❌ `data/augmented/augmented_train.json` - Old augmentation (duplicate)
- ❌ `data/processed/client*_train_merged.json` - Old merged format (not used)
- ❌ `data/processed/client*_train_augmented.json` - Old format (replaced by full_augmented)

### Old Scripts
- ❌ `scripts/quick_start_augmentation.sh` - Old quick start
- ❌ `scripts/run_augmentation_test.sh` - Test script (one-time use)
- ❌ `scripts/run_augmentation_limited.sh` - Limited run (completed)
- ❌ `scripts/run_augmentation_full.sh` - Full run (will be replaced by generate_mocheg_evidence.py)
- ❌ `scripts/run_llm_augmentation.sh` - Old LLM script
- ❌ `scripts/run_simple_augmentation.sh` - Simple augmentation (not used)
- ❌ `scripts/setup_augmentation.sh` - One-time setup (completed)

### Old Documentation (Superseded)
- ❌ `DATA_AUGMENTATION_README.md` - Old augmentation docs (info moved to RESEARCH_DOCUMENTATION.md)
- ❌ `AUGMENTATION_COMPLETE.md` - Old completion doc
- ❌ `AUGMENTATION_SUMMARY.md` - Old summary
- ❌ `OFFLINE_AUGMENTATION_GUIDE.md` - Offline guide (not needed)
- ❌ `AUGMENTED_TRAINING_RESULTS.md` - Results doc (info in RESEARCH_DOCUMENTATION.md)
- ❌ `FIXES_APPLIED.md` - Bug fixes log (historical, can archive)
- ❌ `IMPROVEMENT_STRATEGIES.md` - Strategies (info in ROADMAP_TO_84_PERCENT.md)

### Temporary/Utility Files
- ❌ `check_augmented.py` - Verification script (utility, can keep)
- ❌ `create_llm_splits.py` - Already deleted ✅
- ❌ `baseline/` - Baseline experiments (archive for research paper reference)
- ❌ `outputs/nli_baseline/` - Baseline outputs (archive)
- ❌ `outputs/nli_finetuned/` - Old fine-tuned outputs (archive)
- ❌ `checkpoints/` - Old checkpoints (remove if not used)

### Logs & Temporary
- ❌ `full_augmented_training.log` - Training log (can remove after review)
- ❌ `*.pyc`, `__pycache__/` - Python cache files

---

## 📦 Archival Strategy

### Create Archive Directory
```bash
mkdir -p archive/experiments
mkdir -p archive/old_augmentation
mkdir -p archive/old_docs
mkdir -p archive/baselines
```

### Move to Archive (Keep for Research Paper)
```bash
# Baseline results (KEEP for paper)
mv baseline/ archive/baselines/
mv outputs/nli_baseline/ archive/baselines/
mv outputs/nli_finetuned/ archive/baselines/

# Old augmentation experiments (KEEP limited data for comparison)
mv data/merged/*_limited_llm.json archive/old_augmentation/
mv data/merged/augmented_train_with_evidence_*.json archive/old_augmentation/

# Old documentation (consolidated into RESEARCH_DOCUMENTATION.md)
mv DATA_AUGMENTATION_README.md archive/old_docs/
mv AUGMENTATION_COMPLETE.md archive/old_docs/
mv AUGMENTATION_SUMMARY.md archive/old_docs/
mv OFFLINE_AUGMENTATION_GUIDE.md archive/old_docs/
mv AUGMENTED_TRAINING_RESULTS.md archive/old_docs/
mv FIXES_APPLIED.md archive/old_docs/
mv IMPROVEMENT_STRATEGIES.md archive/old_docs/

# Old experimental code (not used in final pipeline)
mv src/model_improved.py archive/experiments/
mv src/nli_retrieval_baseline.py archive/experiments/
mv src/simple_augmentation.py archive/experiments/
mv src/llm_evidence_augmentation.py archive/experiments/
mv src/data_augmentation_pipeline.py archive/experiments/
mv src/data_merger.py archive/experiments/
mv src/evidence_generator.py archive/experiments/
mv src/retrieval_utils.py archive/experiments/

# Old scripts (completed one-time tasks)
mv scripts/quick_start_augmentation.sh archive/experiments/
mv scripts/run_augmentation_*.sh archive/experiments/
mv scripts/run_llm_augmentation.sh archive/experiments/
mv scripts/run_simple_augmentation.sh archive/experiments/
mv scripts/setup_augmentation.sh archive/experiments/
```

### Safe to Delete (No Research Value)
```bash
# Python cache
rm -rf src/__pycache__/
rm -rf __pycache__/

# Old processed data (duplicates)
rm -f data/processed/client*_train_merged.json
rm -f data/processed/client*_train_augmented.json
rm -f data/augmented/augmented_train.json

# Temporary logs
rm -f full_augmented_training.log

# Old checkpoints (if not needed)
rm -rf checkpoints/model/
```

---

## 📂 Final Clean Structure

```
FL-FMD/
├── config/                      # ✅ Configuration files
├── data/
│   ├── raw/                     # ✅ Original FMD data
│   ├── mocheg/                  # ✅ Mocheg JSONL + processed
│   ├── processed/               # ✅ FL client splits (original)
│   └── merged/
│       ├── augmented_train.json                 # ✅ **MAIN CORPUS (14,756)**
│       ├── client1_train_full_augmented.json    # ✅ FL client 1
│       └── client2_train_full_augmented.json    # ✅ FL client 2
├── src/
│   ├── data_prep.py             # ✅ Data preprocessing
│   ├── mocheg_processor.py      # ✅ Mocheg processing
│   ├── merge_and_augment.py     # ✅ Dataset merging
│   ├── fl_client.py             # ✅ FL client
│   ├── fl_server.py             # ✅ FL server
│   ├── model.py                 # ✅ Model definition
│   ├── evaluate_global.py       # ✅ Evaluation
│   ├── ipfs_utils.py            # ✅ IPFS
│   ├── web3_utils.py            # ✅ Blockchain
│   └── config_utils.py          # ✅ Config loading
├── hardhat-project/             # ✅ Smart contracts
├── model/global_model/          # ✅ Trained weights
├── scripts/
│   ├── start_ipfs.sh            # ✅ IPFS daemon
│   └── start_hardhat.sh         # ✅ Hardhat node
├── generate_mocheg_evidence.py  # ✅ Evidence generation
├── check_augmented.py           # ✅ Verification utility
├── requirements.txt             # ✅ Dependencies
├── Dockerfile                   # ✅ Container setup
├── README.md                    # ✅ Main docs
├── RESEARCH_DOCUMENTATION.md    # ✅ **Complete research record**
├── EXPERIMENTS.md               # ✅ Experiment log
├── ROADMAP_TO_84_PERCENT.md     # ✅ Future roadmap
├── fl_metrics.json              # ✅ FL metrics
├── global_evaluation.json       # ✅ Evaluation results
├── gas_costs.json               # ✅ Gas costs
├── deploy_info.json             # ✅ Deployment info
└── archive/                     # 📦 Archived experiments & docs
    ├── baselines/               # 📦 Baseline results (for paper)
    ├── old_augmentation/        # 📦 Limited augmentation experiments
    ├── old_docs/                # 📦 Consolidated documentation
    └── experiments/             # 📦 Experimental code versions
```

---

## ✅ Next Actions

1. **Review RESEARCH_DOCUMENTATION.md** - Verify all important data captured
2. **Execute archival commands** - Move files to archive/
3. **Delete temporary files** - Clean cache and duplicates
4. **Update FL pipeline** - Make full augmented data default
5. **Generate remaining evidence** - Complete 4,991 Mocheg samples

**Estimated cleanup time**: 10-15 minutes  
**Space saved**: ~500MB (duplicates + cache)
