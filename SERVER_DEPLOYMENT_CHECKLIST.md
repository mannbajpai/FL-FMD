# GPU Server Deployment - Quick Checklist

## 📋 Pre-Deployment (Local Machine - 15 min)

### Step 1: Commit Code to GitHub
```bash
cd /a/fl-fmd
bash commit_for_server.sh

# Or manually:
git add .
git commit -m "Add GPU server setup + improved evidence generation"
git push origin main
```

**Files to commit**:
- ✅ `generate_mocheg_evidence.py` (updated with retry logic)
- ✅ `test_gpu_performance.py` (new GPU test script)
- ✅ `GPU_SERVER_SETUP_GUIDE.md` (complete guide)
- ✅ All documentation (RESEARCH_DOCUMENTATION.md, etc.)

### Step 2: Prepare Dataset
**Option A - AnyDesk File Transfer (Recommended)**:
- Files: `data/merged/augmented_train.json` (82 MB)
- Just drag-and-drop when connected

**Option B - Google Drive**:
```bash
# Create transfer package
mkdir transfer_package
cp data/merged/augmented_train.json transfer_package/
zip -r transfer_package.zip transfer_package/

# Upload to Google Drive, get shareable link
```

---

## 🖥️ Server Deployment (GPU Server via AnyDesk - 45 min)

### Step 3: Connect & Verify GPU
```powershell
# Connect via AnyDesk

# Verify GPU (FIRST THING!)
nvidia-smi

# Should show GPU model, memory, driver version
# If fails: Install NVIDIA drivers from nvidia.com
```

### Step 4: Install Software
```powershell
# Check Python
python --version
# If missing: Download from python.org (v3.10+)

# Check Git
git --version  
# If missing: Download from git-scm.com

# Install Ollama
# Download: https://ollama.com/download/windows
# Run: OllamaSetup.exe
# Pull model: ollama pull llama3.1:8b
```

### Step 5: Setup Project
```powershell
# Clone repo
cd C:\Users\YourUsername\Documents
git clone https://github.com/mannbajpai/FL-FMD.git
cd FL-FMD

# Create virtual environment
python -m venv venv
venv\Scripts\activate

# Install dependencies
pip install requests tqdm
```

### Step 6: Transfer Dataset
**Option A - AnyDesk** (fastest):
- Click "Files" in AnyDesk toolbar
- Navigate to local: `A:\fl-fmd\data\merged\`
- Navigate to server: `C:\Users\...\FL-FMD\data\merged\`
- Drag `augmented_train.json` (82 MB) → Takes ~30 seconds

**Option B - Google Drive**:
- Download from shared link
- Extract to `data/merged/augmented_train.json`

### Step 7: Test GPU Performance ⚡
```powershell
cd C:\Users\...\FL-FMD
venv\Scripts\activate
python test_gpu_performance.py

# Expected output:
# 🔌 Testing Ollama connection... ✅
# 🚀 Testing generation speed... ⏱️ 2-5 seconds
# 🎯 Performance Assessment: 🟢 EXCELLENT - GPU working
# 📊 Full Run Estimate: ~2-5 hours
```

**If test shows SLOW (>30s)**:
- Check `nvidia-smi` shows GPU usage
- Reinstall Ollama (will auto-detect GPU)
- Check NVIDIA drivers installed

---

## 🚀 Evidence Generation (1-5 hours)

### Step 8: Run Generation
```powershell
cd C:\Users\...\FL-FMD
venv\Scripts\activate
python generate_mocheg_evidence.py

# Monitor progress:
# Progress: 100/4991 (2.00%) | Speed: 12.5 samples/s | ETA: 1.2 hours
# Checkpoint saved every 100 samples
```

### Step 9: Monitor GPU (Optional)
```powershell
# Open another PowerShell window
nvidia-smi -l 5  # Update every 5 seconds

# Should show:
# GPU Memory: 3000-5000 MB in use
# GPU-Util: 70-100%
```

**Expected Timeline**:
- RTX 4090/3090: **1-2 hours** (1-2s per sample)
- RTX 3060/2060: **2-4 hours** (2-3s per sample)
- GTX 1660/1060: **4-7 hours** (5-8s per sample)

### Step 10: Verify Output
```powershell
# After completion
python -c "import json; data = json.load(open('data/merged/augmented_train_with_evidence_full.json')); print(f'Samples: {len(data)}'); print(f'Evidence: {sum(1 for d in data if d.get(\"evidence\"))} ({100*sum(1 for d in data if d.get(\"evidence\"))/len(data):.1f}%)')"

# Expected:
# Samples: 14756
# Evidence: 14756 (100.0%)
```

---

## 📤 Transfer Results Back (10 min)

### Step 11: Transfer to Local Machine
**AnyDesk File Transfer**:
- Files → Server: `C:\Users\...\FL-FMD\data\merged\`
- Select: `augmented_train_with_evidence_full.json` (85-90 MB)
- Drag to local: `A:\fl-fmd\data\merged\`
- Transfer time: ~1 minute

**Or upload to Google Drive then download on local**

### Step 12: Commit to GitHub
```bash
# On local machine
cd /a/fl-fmd

# Verify file
python -c "import json; data = json.load(open('data/merged/augmented_train_with_evidence_full.json')); print(f'Samples: {len(data)}, Evidence: {100*sum(1 for d in data if d.get(\"evidence\"))/len(data):.1f}%')"

# Commit
git add data/merged/augmented_train_with_evidence_full.json
git commit -m "Add complete augmented dataset with 100% evidence (GPU generated)"
git push origin main
```

---

## ✅ Success Criteria

- [ ] GPU test shows **<10s response time** (green/yellow)
- [ ] Evidence generation **started successfully**
- [ ] Checkpoints saving **every 100 samples**
- [ ] GPU showing **70-100% utilization** in nvidia-smi
- [ ] Final output: **14,756 samples with 100% evidence**
- [ ] File transferred back to local machine
- [ ] Committed to GitHub

---

## 🎯 After Completion

```bash
# On local machine with complete dataset
cd /a/fl-fmd

# Create FL client splits with 100% evidence
python -c "
import json
import random

# Load complete dataset
with open('data/merged/augmented_train_with_evidence_full.json') as f:
    data = json.load(f)

# Shuffle and split
random.seed(42)
random.shuffle(data)
mid = len(data) // 2

client1 = data[:mid]
client2 = data[mid:]

# Save splits
with open('data/merged/client1_train_full_evidence.json', 'w') as f:
    json.dump(client1, f, indent=2)
    
with open('data/merged/client2_train_full_evidence.json', 'w') as f:
    json.dump(client2, f, indent=2)

print(f'✅ Client 1: {len(client1)} samples')
print(f'✅ Client 2: {len(client2)} samples')
"

# Train FL with full augmented data + 100% evidence
python src/fl_server.py --augmented

# Expected: Baseline 4 with improved performance
# Previous (66% evidence): 52.99% accuracy
# Expected (100% evidence): 58-62% accuracy
```

---

## ⚠️ Troubleshooting

### Problem: GPU not detected
**Solution**:
```powershell
# Install NVIDIA drivers
# Download from: https://www.nvidia.com/Download/index.aspx
# Select your GPU model, download, install, restart

# Reinstall Ollama (will auto-detect GPU after drivers)
# Download: https://ollama.com/download/windows
```

### Problem: Out of memory
**Solution**:
```powershell
# Use smaller model
ollama pull llama3.2:3b

# Update generate_mocheg_evidence.py:
# Change line 11: model: str = "llama3.2:3b"
```

### Problem: Process interrupted
**Solution**:
```powershell
# Script has checkpointing, just re-run
python generate_mocheg_evidence.py

# Will resume from last checkpoint (every 100 samples)
```

---

## 📞 Support

**GPU Server Setup Guide**: See `GPU_SERVER_SETUP_GUIDE.md` for detailed instructions

**Performance Analysis**: See `OLLAMA_PERFORMANCE_ANALYSIS.md` for alternative solutions

**Research Context**: See `RESEARCH_DOCUMENTATION.md` for project overview

---

**Total Time**: 2-6 hours (setup + generation + transfer)

**vs Local CPU**: 125+ hours → **95-98% time saved!** 🎉
