# GPU Server Setup Guide - Evidence Generation

**Date**: December 6, 2024  
**Purpose**: Run Ollama Llama 3.1 8B evidence generation on Windows Server with NVIDIA GPU  
**Expected Time**: 1-2 hours for 4,991 samples (vs 125 hours on CPU!)

---

## 📋 Prerequisites

### Your Current Machine (Preparation)
- ✅ Code files ready (cleaned up)
- ✅ Dataset: `data/merged/augmented_train.json` (14,756 samples, 82MB)
- ✅ GitHub repo: mannbajpai/FL-FMD
- 🎯 Need to: Commit code → Share dataset → Run on GPU server

### Remote Windows Server (via AnyDesk)
- ✅ NVIDIA GPU available
- ⚠️ Need to install: Git, Python, Ollama, CUDA drivers
- ⚠️ Need to setup: Project files, dataset, dependencies

---

## 🚀 Step-by-Step Setup Plan

### Phase 1: Prepare from Local Machine (15 minutes)

#### Step 1.1: Commit Code to GitHub
```bash
cd /a/fl-fmd

# Add all relevant files
git add src/*.py
git add config/*.json
git add generate_mocheg_evidence.py
git add requirements.txt
git add README.md
git add RESEARCH_DOCUMENTATION.md
git add OLLAMA_PERFORMANCE_ANALYSIS.md
git add GPU_SERVER_SETUP_GUIDE.md

# Commit
git commit -m "Add evidence generation script + GPU server setup guide"

# Push to GitHub
git push origin main
```

#### Step 1.2: Prepare Dataset for Transfer
```bash
cd /a/fl-fmd

# Create data package with only essential files
mkdir -p transfer_package
cp data/merged/augmented_train.json transfer_package/
cp data/raw/train.json transfer_package/
cp data/raw/test.json transfer_package/

# Zip the dataset
# Option A: Upload to Google Drive
7z a transfer_package.zip transfer_package/

# Option B: Direct copy via AnyDesk file transfer (faster if available)
```

**File sizes**:
- `augmented_train.json`: 82 MB
- `train.json`: 1.2 MB  
- `test.json`: 900 KB
- **Total**: ~84 MB (quick upload to Drive or AnyDesk transfer)

#### Step 1.3: Upload Dataset to Google Drive (if using Drive)
```
1. Go to https://drive.google.com
2. Upload transfer_package.zip
3. Right-click → Share → Copy link
4. Make sure "Anyone with the link can view" is enabled
```

---

### Phase 2: Setup GPU Server (30-45 minutes)

#### Step 2.1: Connect via AnyDesk
```
1. Open AnyDesk
2. Enter server address
3. Connect and login
```

#### Step 2.2: Verify GPU (First Thing!)
```powershell
# Open PowerShell or Command Prompt
nvidia-smi

# Expected output:
# +-----------------------------------------------------------------------------+
# | NVIDIA-SMI 535.xx    Driver Version: 535.xx    CUDA Version: 12.x          |
# |-------------------------------+----------------------+----------------------+
# | GPU  Name            TCC/WDDM | Bus-Id        Disp.A | Volatile Uncorr. ECC |
# | Fan  Temp  Perf  Pwr:Usage/Cap|         Memory-Usage | GPU-Util  Compute M. |
# |===============================+======================+======================|
# |   0  NVIDIA GeForce ...  On   | 00000000:01:00.0  On |                  N/A |
# ...
```

**If nvidia-smi fails**: Install NVIDIA drivers from https://www.nvidia.com/Download/index.aspx

#### Step 2.3: Install Python (if not installed)
```powershell
# Check if Python exists
python --version

# If not installed, download Python 3.10+
# Go to: https://www.python.org/downloads/
# Download: Python 3.10.x or 3.11.x Windows installer
# Run installer, CHECK "Add Python to PATH"
```

#### Step 2.4: Install Git (if not installed)
```powershell
# Check if Git exists
git --version

# If not installed, download Git for Windows
# Go to: https://git-scm.com/download/win
# Download and install with default settings
```

#### Step 2.5: Install Ollama with GPU Support
```powershell
# Download Ollama for Windows
# Go to: https://ollama.com/download/windows
# Download OllamaSetup.exe
# Run installer (will automatically detect NVIDIA GPU)

# After installation, verify
ollama --version

# Pull Llama 3.1 8B model
ollama pull llama3.1:8b

# This will download ~4.5GB, takes 5-10 minutes depending on internet
```

**IMPORTANT**: Ollama on Windows with NVIDIA GPU will automatically use CUDA if drivers are installed. Verify with:
```powershell
ollama run llama3.1:8b "Hello, test GPU"
# Should see fast response (1-2 seconds) if GPU is working
# If slow (10+ seconds), GPU may not be enabled
```

#### Step 2.6: Clone GitHub Repository
```powershell
# Navigate to working directory
cd C:\Users\YourUsername\Documents
# or
cd D:\Projects

# Clone repository
git clone https://github.com/mannbajpai/FL-FMD.git
cd FL-FMD

# Verify files
dir
```

#### Step 2.7: Download Dataset
**Option A: From Google Drive**
```powershell
# Download from Drive link using browser
# Or use gdown if available:
pip install gdown
gdown "DRIVE_FILE_ID" -O transfer_package.zip

# Extract
tar -xf transfer_package.zip
# or use 7-Zip GUI
```

**Option B: Direct Transfer via AnyDesk** (Faster!)
```
1. In AnyDesk window, click File Transfer icon
2. Navigate to A:\fl-fmd\transfer_package\ on local machine
3. Navigate to C:\Users\...\FL-FMD\ on server
4. Drag and drop:
   - augmented_train.json → data/merged/
   - train.json → data/raw/
   - test.json → data/raw/
```

#### Step 2.8: Install Python Dependencies
```powershell
cd C:\Users\...\FL-FMD

# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate

# Install dependencies
pip install --upgrade pip
pip install requests tqdm

# Verify installation
python -c "import requests, tqdm; print('Dependencies OK')"
```

---

### Phase 3: Run Evidence Generation (1-2 hours for 4,991 samples)

#### Step 3.1: Test Ollama GPU Performance
```powershell
cd C:\Users\...\FL-FMD

# Test single request
python -c "
import requests
import json
import time

prompt = 'Generate 2 sentences about Bitcoin price volatility.'
start = time.time()

response = requests.post('http://localhost:11434/api/generate', 
    json={'model': 'llama3.1:8b', 'prompt': prompt, 'stream': False},
    timeout=30)

elapsed = time.time() - start
print(f'Response time: {elapsed:.1f}s')
print(f'Text: {response.json()[\"response\"][:100]}...')
"

# Expected with GPU: 2-5 seconds
# Expected with CPU: 30-90 seconds
```

**If response is slow (>10s)**, verify GPU is being used:
```powershell
# While Ollama is running, open another terminal:
nvidia-smi

# Should show:
# |   0  NVIDIA GeForce ...      |  ...  | 3000-5000MB (GPU memory in use)
# |  ...                         |  ...  | 50-100% GPU-Util
```

#### Step 3.2: Run Evidence Generation
```powershell
cd C:\Users\...\FL-FMD
venv\Scripts\activate

# Run generation script
python generate_mocheg_evidence.py

# Expected output:
# Starting evidence generation for Mocheg samples...
# Total samples to process: 4991
# Progress: 0/4991 (0.00%) | Speed: 0.00 samples/s | ETA: calculating...
# Progress: 100/4991 (2.00%) | Speed: 12.5 samples/s | ETA: 00:06:30
# ...
# Checkpoint saved: 1000/4991 samples
# ...
# ✅ Evidence generation complete!
# Total time: 1h 23m
# Output saved to: data/merged/augmented_train_with_full_evidence.json
```

**Performance Expectations**:
- **With GPU**: 8-15 samples/second → 5-10 minutes per 1000 samples → **1-2 hours total**
- **With CPU**: 0.5-1 sample/second → 15-30 minutes per 1000 samples → **125 hours total**

#### Step 3.3: Monitor Progress
The script saves checkpoints every 100 samples:
```powershell
# Check checkpoint files (in case of interruption)
dir data\merged\mocheg_evidence_checkpoint_*.json

# If interrupted, script will auto-resume from last checkpoint
python generate_mocheg_evidence.py  # Will skip already processed samples
```

#### Step 3.4: Verify Output
```powershell
# Check output file
python -c "
import json

with open('data/merged/augmented_train_with_full_evidence.json') as f:
    data = json.load(f)
    
print(f'Total samples: {len(data)}')

with_evidence = sum(1 for d in data if d.get('evidence'))
print(f'Samples with evidence: {with_evidence}/{len(data)} ({100*with_evidence/len(data):.1f}%)')

print('\nSample with generated evidence:')
for d in data[-10:]:  # Check last 10 (newly generated)
    if d.get('evidence'):
        print(f\"Claim: {d['claim'][:80]}...\")
        print(f\"Label: {d['label']}\")
        print(f\"Evidence: {d['evidence'][:150]}...\")
        break
"

# Expected output:
# Total samples: 14756
# Samples with evidence: 14756/14756 (100.0%)
# 
# Sample with generated evidence:
# Claim: Bitcoin price volatility increases market uncertainty...
# Label: support
# Evidence: Recent market analysis shows Bitcoin's price fluctuations have created...
```

---

### Phase 4: Transfer Results Back (10 minutes)

#### Step 4.1: Package Output
```powershell
cd C:\Users\...\FL-FMD

# Create output package
mkdir transfer_back
copy data\merged\augmented_train_with_full_evidence.json transfer_back\
copy data\merged\mocheg_evidence_checkpoint_*.json transfer_back\

# Zip for transfer
tar -czf transfer_back.zip transfer_back\
```

#### Step 4.2: Transfer Back to Local Machine
**Option A: Upload to Google Drive**
```
1. Open browser on server
2. Go to https://drive.google.com
3. Upload transfer_back.zip
4. Share link
5. Download on local machine
```

**Option B: AnyDesk Direct Transfer** (Faster!)
```
1. In AnyDesk, open File Transfer
2. Navigate to C:\Users\...\FL-FMD\transfer_back\ on server
3. Navigate to A:\fl-fmd\data\merged\ on local machine
4. Drag and drop augmented_train_with_full_evidence.json
```

#### Step 4.3: Update Local Repository
```bash
# On local machine
cd /a/fl-fmd

# Place transferred file
# (if using Drive)
unzip ~/Downloads/transfer_back.zip
cp transfer_back/augmented_train_with_full_evidence.json data/merged/

# Verify
python -c "
import json
with open('data/merged/augmented_train_with_full_evidence.json') as f:
    data = json.load(f)
print(f'Samples: {len(data)}')
with_evidence = sum(1 for d in data if d.get('evidence'))
print(f'Evidence coverage: {100*with_evidence/len(data):.1f}%')
"

# Expected: 14756 samples, 100.0% evidence coverage

# Commit to GitHub
git add data/merged/augmented_train_with_full_evidence.json
git commit -m "Add complete augmented dataset with 100% evidence coverage (generated on GPU server)"
git push origin main
```

---

## 🎯 Quick Reference Commands

### Server Setup (One-Time)
```powershell
# 1. Verify GPU
nvidia-smi

# 2. Install Ollama
# Download from https://ollama.com/download/windows
ollama pull llama3.1:8b

# 3. Clone repo
git clone https://github.com/mannbajpai/FL-FMD.git
cd FL-FMD

# 4. Setup Python
python -m venv venv
venv\Scripts\activate
pip install requests tqdm

# 5. Transfer dataset (via AnyDesk or Drive)
# Place augmented_train.json in data/merged/
```

### Run Evidence Generation
```powershell
cd C:\Users\...\FL-FMD
venv\Scripts\activate
python generate_mocheg_evidence.py

# Monitor with nvidia-smi in another terminal
nvidia-smi -l 5  # Update every 5 seconds
```

### Transfer Results Back
```powershell
# Via AnyDesk File Transfer:
# Drag data/merged/augmented_train_with_full_evidence.json 
# from server to local machine
```

---

## ⚠️ Troubleshooting

### Issue 1: Ollama Not Using GPU
**Symptoms**: Response time >10 seconds, nvidia-smi shows 0% GPU usage

**Solution**:
```powershell
# Check Ollama is using GPU
ollama show llama3.1:8b

# Should see "GPU layers: 33/33" or similar
# If showing "GPU layers: 0/33", GPU not detected

# Reinstall Ollama after ensuring NVIDIA drivers are installed
# Download drivers from: https://www.nvidia.com/Download/index.aspx
```

### Issue 2: Out of Memory Error
**Symptoms**: `CUDA out of memory` or `Failed to allocate`

**Solution**:
```powershell
# Check GPU memory
nvidia-smi

# If GPU has <6GB VRAM, use smaller model:
ollama pull llama3.2:3b

# Update generate_mocheg_evidence.py:
# MODEL_NAME = "llama3.2:3b"
```

### Issue 3: Script Interrupted
**Symptoms**: Process stopped mid-execution

**Solution**:
```powershell
# Script has checkpoint system, just re-run
python generate_mocheg_evidence.py

# Will automatically resume from last checkpoint (every 100 samples)
```

### Issue 4: Slow Performance Despite GPU
**Symptoms**: GPU shows usage but still 10+ seconds per request

**Solution**:
```powershell
# Close other GPU applications (Chrome with hardware acceleration, games, etc.)

# Check if multiple Ollama instances running
tasklist | findstr ollama
# If multiple, kill extras:
taskkill /F /IM ollama.exe
ollama serve  # Restart
```

---

## 📊 Performance Comparison

| Setup | Hardware | Time per Sample | Total Time (4,991) | GPU Usage |
|-------|----------|----------------|-------------------|-----------|
| **Local CPU** | i5/i7, 10GB RAM | 90-120s | **125 hours** | N/A |
| **Server CPU** | Xeon, 32GB RAM | 30-60s | 42-83 hours | N/A |
| **Server GPU (GTX 1660)** | 6GB VRAM | 5-8s | 7-11 hours | 90-100% |
| **Server GPU (RTX 3060)** | 12GB VRAM | 2-4s | **2-5 hours** | 70-90% |
| **Server GPU (RTX 4090)** | 24GB VRAM | 1-2s | **1-3 hours** | 50-70% |

**Expected**: With any decent NVIDIA GPU (GTX 1660 or better), complete in **1-5 hours** vs 125 hours on CPU!

---

## ✅ Success Checklist

### Before Starting
- [ ] Code committed to GitHub (mannbajpai/FL-FMD)
- [ ] Dataset uploaded to Drive or ready for AnyDesk transfer
- [ ] AnyDesk connection working to GPU server

### Server Setup
- [ ] GPU verified with `nvidia-smi`
- [ ] Python installed (`python --version`)
- [ ] Git installed (`git --version`)
- [ ] Ollama installed with Llama 3.1 8B (`ollama list`)
- [ ] Repository cloned
- [ ] Dataset transferred to `data/merged/`
- [ ] Dependencies installed (`pip list | findstr requests`)

### Execution
- [ ] Test request runs in 2-5 seconds (GPU working)
- [ ] Evidence generation script started
- [ ] Progress monitoring (checkpoints every 100 samples)
- [ ] Completion with 100% evidence coverage

### Transfer Back
- [ ] Output file verified (14,756 samples, 100% evidence)
- [ ] Transferred back to local machine
- [ ] Committed to GitHub
- [ ] Ready for FL training with full dataset

---

## 🚀 After Completion

Once you have `augmented_train_with_full_evidence.json` on your local machine:

```bash
# 1. Create new FL client splits with 100% evidence
python create_llm_splits.py --full-evidence

# 2. Train FL with complete augmented data
python src/fl_server.py --augmented

# Expected: 52.99% → 58-62% accuracy with full data + 100% evidence

# 3. Document results in RESEARCH_DOCUMENTATION.md as Baseline 4

# 4. Proceed to QLoRA implementation for 75-80% target
```

---

*Total time from server login to completion: **2-4 hours** (vs 125 hours on local CPU)*

**Next**: [ROADMAP_TO_84_PERCENT.md](ROADMAP_TO_84_PERCENT.md) - Implement QLoRA for target performance
