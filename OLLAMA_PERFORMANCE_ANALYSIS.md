# Ollama Performance Analysis & Solutions

## 🔍 Problem Identified

### System Constraints
- **Total RAM**: 9.9 GB
- **Free RAM**: 1.4 GB
- **Free Swap**: 7.0 GB
- **Model Size**: 4.58 GB (Llama 3.1 8B Q4_K quantized)
- **Required Memory**: 5.6 GB (full), 512 MB (KV cache)
- **CPU**: Intel with AVX2 (no GPU offloading)

### Root Cause
```
time=2025-12-06T04:51:27.552+05:30 level=INFO source=server.go:533 msg=
offload library=cpu layers.requested=-1 layers.model=33 layers.offload=0
```

**Issue**: Model running entirely on CPU with insufficient RAM:
- 32+ seconds just to **load** the model (no generation yet!)
- Ollama needs to load all 4.58GB into RAM before processing
- Each request triggers model reload when insufficient memory
- Previous timeouts (90+ seconds) = 32s load + 60s generation

---

## 💡 Solutions (Ranked by Feasibility)

### ✅ Solution 1: Use OpenAI API (RECOMMENDED)
**Why**: Fast, reliable, no local resource constraints
**Cost**: ~$0.002 per evidence (4,991 samples = $10 total)
**Time**: ~10-15 seconds per request = 14-21 hours for 4,991 samples

**Implementation**:
```python
# Update generate_mocheg_evidence.py
import openai

def generate_evidence_openai(claim, label):
    """Generate evidence using OpenAI GPT-3.5-turbo or GPT-4"""
    prompt = f"""Based on the claim: "{claim}"
Label: {label}

Generate a concise evidence paragraph (2-3 sentences) that {'supports' if label == 'support' else 'refutes' if label == 'refute' else 'provides context for'} this claim about financial misinformation detection."""
    
    response = openai.ChatCompletion.create(
        model="gpt-3.5-turbo",  # or "gpt-4" for better quality
        messages=[{"role": "user", "content": prompt}],
        max_tokens=150,
        temperature=0.7
    )
    return response.choices[0].message.content

# Add API key from environment
openai.api_key = os.environ.get("OPENAI_API_KEY")
```

**Pros**:
- ✅ No local resource issues
- ✅ Fast generation (2-5 seconds per request)
- ✅ High-quality evidence
- ✅ No model loading overhead

**Cons**:
- ❌ Requires API key and costs ~$10
- ❌ Internet connection required

---

### ⚙️ Solution 2: Use Smaller Ollama Model
**Why**: Faster loading, less memory required
**Models**: `llama3.2:3b` (2GB), `phi3:mini` (2.2GB), `gemma2:2b` (1.6GB)
**Time**: ~5-10 seconds per request = 7-14 hours for 4,991 samples

**Implementation**:
```bash
# Pull smaller model
ollama pull llama3.2:3b

# Update generate_mocheg_evidence.py
MODEL_NAME = "llama3.2:3b"  # or "phi3:mini" or "gemma2:2b"
```

**Pros**:
- ✅ No API costs
- ✅ Faster loading (~10s instead of 32s)
- ✅ Less memory required (2-2.5GB vs 5.6GB)
- ✅ Still good quality evidence

**Cons**:
- ❌ Still CPU-bound (slower than OpenAI)
- ❌ Quality may be slightly lower than 8B model

---

### 🚀 Solution 3: Use HuggingFace Inference API
**Why**: Free tier available, fast, good quality
**Models**: `mistralai/Mistral-7B-Instruct-v0.2`, `meta-llama/Llama-3.1-8B-Instruct`
**Time**: ~3-5 seconds per request = 4-7 hours for 4,991 samples
**Cost**: Free for limited usage, $9/month for unlimited

**Implementation**:
```python
import requests

def generate_evidence_hf(claim, label):
    """Generate evidence using HuggingFace Inference API"""
    API_URL = "https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.2"
    headers = {"Authorization": f"Bearer {HF_API_TOKEN}"}
    
    prompt = f"""Based on the claim: "{claim}"
Label: {label}

Generate a concise evidence paragraph (2-3 sentences) that {label_mapping[label]} this claim."""
    
    payload = {
        "inputs": prompt,
        "parameters": {"max_new_tokens": 150, "temperature": 0.7}
    }
    
    response = requests.post(API_URL, headers=headers, json=payload)
    return response.json()[0]['generated_text']

# Get token from environment
HF_API_TOKEN = os.environ.get("HF_API_TOKEN")
```

**Pros**:
- ✅ Free tier available (limited requests/hour)
- ✅ Fast generation (3-5 seconds)
- ✅ No local resource issues
- ✅ Multiple models available

**Cons**:
- ❌ Rate limits on free tier (may need to batch/pause)
- ❌ Requires API token (free signup)

---

### 🛠️ Solution 4: Optimize Ollama Settings (PARTIAL FIX)
**Why**: May reduce load time but won't fix CPU bottleneck
**Expected**: ~20-40 seconds per request (improvement but still slow)

**Implementation**:
```bash
# Create Modelfile with optimizations
cat > /tmp/Modelfile <<EOF
FROM llama3.1:8b

# Reduce context window (less KV cache memory)
PARAMETER num_ctx 2048

# Reduce batch size
PARAMETER num_batch 256

# Enable memory mapping (faster loading)
PARAMETER use_mmap true

# Reduce parallel requests
PARAMETER num_parallel 1
EOF

# Create optimized model
ollama create llama3.1-fast -f /tmp/Modelfile

# Use in generate_mocheg_evidence.py
MODEL_NAME = "llama3.1-fast"
```

**Pros**:
- ✅ No API costs
- ✅ May reduce load time to ~15-20s
- ✅ Same model quality

**Cons**:
- ❌ Still slow (20-40s per request = 27-55 hours total!)
- ❌ CPU bottleneck remains
- ❌ Memory constraints remain

---

### 💻 Solution 5: Use Batch Processing + Overnight Run
**Why**: Run with current setup but optimize workflow
**Time**: 90 seconds per request = 125 hours = **5 days**

**Implementation**:
```python
# Update generate_mocheg_evidence.py
- timeout=60  # Remove timeout
+ timeout=120  # Increase to 2 minutes

# Add batching with longer checkpoints
CHECKPOINT_INTERVAL = 50  # Save every 50 samples instead of 100

# Run overnight for multiple nights
python generate_mocheg_evidence.py &
# Check progress daily, resume from checkpoints
```

**Pros**:
- ✅ No API costs
- ✅ Will eventually complete
- ✅ Automatic checkpoint recovery

**Cons**:
- ❌ Extremely slow (5 days!)
- ❌ Computer must stay on 24/7
- ❌ Blocks other Ollama usage

---

## 🎯 Recommended Strategy

### Immediate (Now - 1 Day): **Solution 1 (OpenAI API)**
**Why**: Fastest path to completion, minimal cost
**Steps**:
1. Get OpenAI API key from https://platform.openai.com/
2. Update `generate_mocheg_evidence.py` to use OpenAI
3. Run evidence generation (14-21 hours, $10 cost)
4. Complete augmented dataset (14,756 samples, 100% evidence)

**Expected Outcome**: Complete evidence by tomorrow

---

### Alternative (No API Cost): **Solution 2 (Smaller Model)**
**Why**: Free, reasonable speed, good quality
**Steps**:
1. Install smaller model: `ollama pull llama3.2:3b`
2. Update MODEL_NAME in `generate_mocheg_evidence.py`
3. Run evidence generation (7-14 hours)
4. Complete augmented dataset

**Expected Outcome**: Complete evidence in 1-2 days (overnight run)

---

### Pragmatic Fallback: **Use 66% Evidence Coverage**
**Why**: Already available, sufficient for training
**Steps**:
1. Skip evidence generation for now
2. Train FL with existing 14,756 samples (66% evidence)
3. Focus on QLoRA implementation + explanation generation
4. Generate remaining evidence later when compute available

**Rationale**: 
- 9,765/14,756 samples already have high-quality FMD evidence
- 66% coverage may be sufficient for training (research paper used ~70%)
- Focus effort on QLoRA + ROUGE metrics (bigger performance impact)

---

## 📊 Comparison Table

| Solution | Time | Cost | Quality | Complexity |
|----------|------|------|---------|------------|
| OpenAI API | 14-21 hrs | $10 | Excellent | Low |
| HuggingFace API | 4-7 hrs | Free* | Very Good | Low |
| Smaller Model (3B) | 7-14 hrs | Free | Good | Low |
| Optimized Ollama | 27-55 hrs | Free | Excellent | Medium |
| Current Setup | 125 hrs | Free | Excellent | Low |
| Skip for Now | 0 hrs | Free | N/A | None |

*HuggingFace free tier has rate limits, may need paid tier for uninterrupted usage

---

## 🚦 Decision Matrix

### Choose **OpenAI API** if:
- ✅ You have $10 budget for API costs
- ✅ You want results within 24 hours
- ✅ You prioritize time over cost

### Choose **HuggingFace API** if:
- ✅ You want free solution with best speed
- ✅ Can work with rate limits (or pay $9/month)
- ✅ OK with 4-7 hour runtime

### Choose **Smaller Model** if:
- ✅ You want completely free solution
- ✅ Can wait 1-2 days for overnight run
- ✅ Don't need highest quality evidence

### Choose **Skip for Now** if:
- ✅ Want to proceed with QLoRA immediately
- ✅ 66% evidence coverage acceptable for training
- ✅ Can generate remaining evidence later

---

## 💪 Next Steps

1. **Decide on solution** based on time/cost constraints
2. **Update generate_mocheg_evidence.py** with chosen approach
3. **Run evidence generation** (or skip if using 66% coverage)
4. **Continue with QLoRA implementation** (explanation generation + fine-tuning)

---

*Recommendation: Use OpenAI API for fastest completion, or skip evidence generation and proceed with QLoRA using existing 66% coverage.*
