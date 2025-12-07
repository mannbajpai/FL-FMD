# FL-FMD Files Manifest

**Last Updated**: December 6, 2024  
**Status**: Production-ready codebase with archived experiments

---

## 📂 Active Production Files

### Source Code (`src/`)
| File | Purpose | Status |
|------|---------|--------|
| `__init__.py` | Package initialization | ✅ Active |
| `config_utils.py` | Configuration loading utilities | ✅ Active |
| `data_prep.py` | Data preprocessing pipeline | ✅ Active |
| `mocheg_processor.py` | Mocheg dataset processing + label normalization | ✅ Active |
| `merge_and_augment.py` | Dataset merging + 5× FMD oversampling | ✅ Active |
| `fl_client.py` | FL client training logic | ✅ Active |
| `fl_server.py` | FL server orchestration | ✅ Active |
| `model.py` | CrossEncoder NLI model definition | ✅ Active |
| `evaluate_global.py` | Global model evaluation | ✅ Active |
| `ipfs_utils.py` | IPFS integration for model storage | ✅ Active |
| `web3_utils.py` | Blockchain integration | ✅ Active |
| `generate_report.py` | Report generation utilities | ✅ Active |

### Scripts (`scripts/`)
| File | Purpose | Status |
|------|---------|--------|
| `start_ipfs.sh` | Start IPFS daemon | ✅ Active |
| `start_hardhat.sh` | Start Hardhat local blockchain | ✅ Active |
| `deploy_contract.sh` | Deploy smart contracts | ✅ Active |

### Root-level Utilities
| File | Purpose | Status |
|------|---------|--------|
| `generate_mocheg_evidence.py` | Generate evidence for 4,991 Mocheg samples using Llama 3.1 8B | ⏳ Pending (Ollama timeout issues) |
| `check_augmented.py` | Verification utility for augmented data | ✅ Active |

### Configuration (`config/`)
| File | Purpose | Values |
|------|---------|--------|
| `model_config.json` | Model hyperparameters | CrossEncoder settings, training params |
| `nli_config.json` | NLI baseline configuration | deberta-v3-small, batch size, learning rate |
| `server_config.json` | FL server settings | 2 clients, 3 rounds, aggregation strategy |

### Blockchain (`hardhat-project/`)
| Directory | Purpose | Status |
|-----------|---------|--------|
| `contracts/` | Smart contract Solidity code | ✅ Active |
| `deploy/` | Deployment scripts | ✅ Active |
| `artifacts/` | Compiled contracts | ✅ Active |
| `cache/` | Hardhat cache | ✅ Active |

---

## 📊 Data Files

### Main Training Corpus (`data/merged/`)
| File | Samples | Evidence | Purpose |
|------|---------|----------|---------|
| `augmented_train.json` | **14,756** | 66% | **MAIN CORPUS** (6,944 merged + 5× FMD oversampling) |
| `client1_train_full_augmented.json` | 7,378 | 66% | FL Client 1 split |
| `client2_train_full_augmented.json` | 7,378 | 66% | FL Client 2 split |

### Original Data (`data/raw/`)
| File | Samples | Purpose |
|------|---------|---------|
| `train.json` | 1,084 | Original FMD training |
| `test.json` | 869 | Original FMD test |

### Mocheg Data (`data/mocheg/`)
| File | Format | Samples | Purpose |
|------|--------|---------|---------|
| `mocheg_train.jsonl` | JSONL | 4,487 | Raw Mocheg training |
| `mocheg_val.jsonl` | JSONL | 562 | Raw Mocheg validation |
| `mocheg_test.jsonl` | JSONL | 588 | Raw Mocheg test |
| `processed_train.json` | JSON | 4,487 | Processed with label normalization |
| `processed_dev.json` | JSON | 562 | Processed validation |
| `processed_test.json` | JSON | 588 | Processed test |

### Original Processed (`data/processed/`)
| File | Samples | Purpose |
|------|---------|---------|
| `client1_train.json` | 542 | Original FMD Client 1 |
| `client2_train.json` | 542 | Original FMD Client 2 |
| `client1_test.json` | 435 | Client 1 test split |
| `client2_test.json` | 434 | Client 2 test split |

---

## 📈 Models & Metrics

### Trained Models
| Location | Description | Performance |
|----------|-------------|-------------|
| `model/global_model/` | Final FL global model (limited data) | 52.99% accuracy, 23.09% F1 |

### Metrics Files
| File | Content | Purpose |
|------|---------|---------|
| `fl_metrics.json` | FL training metrics | Round-by-round performance, client metrics |
| `global_evaluation.json` | Global model evaluation | Final test accuracy, F1, precision, recall |
| `gas_costs.json` | Blockchain gas costs | Transaction costs for model sharing |
| `deploy_info.json` | Smart contract deployment | Contract addresses, deployment timestamps |

---

## 📚 Documentation

### Research Paper Documentation
| File | Content | Purpose |
|------|---------|---------|
| `RESEARCH_DOCUMENTATION.md` | **Complete experimental history** | All baselines, experiments, results, artifacts |
| `EXPERIMENTS.md` | Detailed experiment log | Chronological record of experiments |
| `ROADMAP_TO_84_PERCENT.md` | Path to target performance | Three-phase strategy to reach 82.94% overall |
| `README.md` | Main project documentation | Setup, usage, architecture |

### Project Management
| File | Content | Purpose |
|------|---------|---------|
| `CLEANUP_PLAN.md` | File cleanup strategy | Keep vs remove decisions |
| `FILES_MANIFEST.md` | **This file** | Complete file inventory |

### Configuration
| File | Content |
|------|---------|
| `requirements.txt` | Python dependencies |
| `Dockerfile` | Container setup |

---

## 📦 Archived Files

### Baselines (`archive/baselines/`)
- `baseline/FMD_prompting.ipynb` - Initial NLI baseline experiments
- `baseline/prompting_results.json` - Baseline results (54.68% accuracy)
- `outputs/nli_baseline/` - NLI baseline model outputs
- `outputs/nli_finetuned/` - Fine-tuned NLI outputs

### Old Augmentation Experiments (`archive/old_augmentation/`)
- `augmented_train_with_evidence_1000.json` - Test run with 1,000 samples
- `augmented_train_with_evidence_test.json` - Small test run
- `client1_train_limited_llm.json` - Limited data client 1 (500 samples)
- `client2_train_limited_llm.json` - Limited data client 2 (500 samples)

**Purpose**: Preserve limited-data experiments for research paper comparison

### Old Documentation (`archive/old_docs/`)
- `AUGMENTED_TRAINING_RESULTS.md` - Limited LLM training results
- `FIXES_APPLIED.md` - Bug fixes log
- `IMPROVEMENT_STRATEGIES.md` - Old improvement strategies

**Purpose**: Historical record, info consolidated into RESEARCH_DOCUMENTATION.md

### Experimental Code (`archive/experiments/`)
**Superseded source files**:
- `model_improved.py` - Old class weighting (replaced by fl_client.py)
- `nli_retrieval_baseline.py` - Baseline only (not used in FL)
- `simple_augmentation.py` - Simple augmentation (replaced by merge_and_augment.py)
- `llm_evidence_augmentation.py` - Old evidence generator (replaced by generate_mocheg_evidence.py)
- `data_augmentation_pipeline.py` - Old pipeline
- `data_merger.py` - Old merger
- `evidence_generator.py` - Old FAISS-based generator
- `retrieval_utils.py` - Old retrieval utils

**Old scripts** (completed one-time tasks):
- `quick_start_augmentation.sh`
- `run_augmentation_full.sh`
- `run_augmentation_limited.sh`
- `run_augmentation_test.sh`
- `run_llm_augmentation.sh`
- `run_simple_augmentation.sh`
- `setup_augmentation.sh`

**Total archived**: 15 files (8 Python, 7 Bash scripts)

---

## 🎯 Key Metrics Summary

### Current Performance (Baseline 3)
- **Accuracy**: 52.99%
- **Micro-F1**: 23.09%
- **Training Data**: 1,000 samples (limited augmented data)
- **Evidence Coverage**: 100% (for limited dataset)

### Available Data
- **Main Corpus**: 14,756 samples (augmented_train.json)
- **Evidence Coverage**: 66.2% (9,765/14,756 with FMD evidence)
- **Remaining**: 4,991 Mocheg samples need evidence generation
- **Label Distribution**: refute 53.3%, support 35.0%, nei 11.7%

### Research Paper Target
- **Micro-F1**: 84.67% (classification)
- **ROUGE-1**: 81.21% (explanation)
- **Overall**: 82.94% (average)

### Performance Gap
- **Classification**: -61.58% (52.99% → 84.67%)
- **Explanation**: Missing (no ROUGE scores yet)
- **Critical**: Need explanation generation + QLoRA fine-tuning

---

## 🚀 Next Steps

### Immediate (File Organization) ✅ DONE
1. ✅ Create archive directories
2. ✅ Move experimental files to archive/
3. ✅ Remove temporary/cache files
4. ✅ Create FILES_MANIFEST.md

### Short-term (Evidence Generation) ⏳ PENDING
1. Resolve Ollama timeout issues (90+ seconds per request)
2. Complete evidence generation for 4,991 Mocheg samples
3. Create augmented_train_with_full_evidence.json (14,756 samples, 100% evidence)
4. Generate new FL client splits from complete data

### Medium-term (Full Training) ⏳ PENDING
1. Train FL with full augmented data (14,756 samples)
2. Establish new baseline (expected: 58-62% accuracy)
3. Document as Baseline 4 in RESEARCH_DOCUMENTATION.md

### Long-term (QLoRA Implementation) ⏳ PENDING
1. Implement explanation generation (T5 or Llama)
2. Add ROUGE score evaluation
3. Implement QLoRA fine-tuning
4. Target: 75-80% overall (Micro-F1 + ROUGE-1)

---

## 📊 Storage Overview

### Active Files
- **Source Code**: ~200 KB (12 Python files)
- **Data**: ~164 MB (augmented datasets)
- **Models**: ~400 MB (global_model checkpoint)
- **Blockchain**: ~50 MB (Hardhat artifacts)
- **Total Active**: ~814 MB

### Archived Files
- **Baselines**: 137 KB (experiment results for paper)
- **Old Augmentation**: 15 MB (limited data experiments)
- **Old Docs**: 32 KB (consolidated documentation)
- **Experiments**: 136 KB (superseded code)
- **Total Archived**: ~15.3 MB

### Total Project Size: ~830 MB

---

## 🔒 Critical Files (DO NOT DELETE)

1. **RESEARCH_DOCUMENTATION.md** - Complete experimental history for paper
2. **data/merged/augmented_train.json** - Main corpus (14,756 samples)
3. **data/merged/client*_train_full_augmented.json** - FL client splits
4. **model/global_model/** - Trained model weights
5. **archive/baselines/** - Baseline results for paper comparison
6. **archive/old_augmentation/** - Limited data experiments for paper
7. **config/*.json** - All configuration files
8. **hardhat-project/** - Smart contracts (required for FL)

---

*End of Manifest*
