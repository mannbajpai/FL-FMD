# 🚀 Strategies to Improve FL-FMD Performance (Target: 60-70% Accuracy)

## 🔍 Root Cause Analysis

**Critical Issue Discovered**: Severe **train-test label distribution mismatch**

### Label Distribution Analysis:
```
Training Data (Client 1):
- refute: 423 (45.2%)
- support: 363 (38.8%)
- nei: 150 (16.0%)

Training Data (Client 2):
- refute: 283 (45.3%)
- support: 234 (37.4%)
- nei: 108 (17.3%)

Global Test Data:
- nei: 683 (52.4%)     ← Test is NEI-dominated!
- support: 440 (33.7%)
- refute: 181 (13.9%)  ← Only 14% refute in test!
```

**Problem**: Model learns that "refute" is most common (45% in training) but test set is 52% "nei"! This causes catastrophic overfitting where model collapses to predicting only "refute".

---

## 💡 Solution Strategies (Ranked by Impact)

### 🥇 **Priority 1: Fix Class Imbalance (HIGHEST IMPACT)**

#### Option 1A: Class Weighting (✅ Fastest, Implemented)
**File**: `src/model_improved.py` (already created)

**Changes**:
- Added `calculate_class_weights()` function that computes inverse frequency weights
- Added `train_one_epoch_nli_weighted()` with weighted CrossEntropyLoss
- Added label smoothing (0.1) to prevent overconfidence
- Added weight decay (0.01) for regularization
- Added gradient clipping (max_norm=1.0) for stability

**Usage**:
```python
# In fl_client.py, replace train_one_epoch_nli with:
from model_improved import train_one_epoch_nli_weighted
loss = train_one_epoch_nli_weighted(model, train_dataloader, train_records)
```

**Expected Impact**: +5-10% accuracy by balancing class importance

#### Option 1B: SMOTE Oversampling (⭐ Best for Data Augmentation)
**Install**:
```bash
pip install imbalanced-learn
```

**Implementation** in `src/data_prep.py`:
```python
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import LabelEncoder
import numpy as np

def balance_training_data(records):
    """
    Apply SMOTE to balance training classes.
    """
    # Extract features (we'll use TF-IDF of claims as proxy)
    from sklearn.feature_extraction.text import TfidfVectorizer
    
    claims = [r['claim'] for r in records]
    labels = [r['label'] for r in records]
    
    # Vectorize claims
    vectorizer = TfidfVectorizer(max_features=100)
    X = vectorizer.fit_transform(claims).toarray()
    
    # Encode labels
    le = LabelEncoder()
    y = le.fit_transform(labels)
    
    # Apply SMOTE
    smote = SMOTE(random_state=42, k_neighbors=3)
    X_resampled, y_resampled = smote.fit_resample(X, y)
    
    print(f"📊 Original distribution: {Counter(labels)}")
    print(f"✅ Balanced distribution: {Counter(le.inverse_transform(y_resampled))}")
    
    # Note: You'll need to regenerate full records from resampled data
    # This is a simplified example - full implementation requires careful handling
    
    return resampled_records
```

**Expected Impact**: +8-12% accuracy by creating synthetic balanced examples

#### Option 1C: Focal Loss (🔥 Best for Hard Examples)
```python
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha  # Class weights
        self.gamma = gamma   # Focusing parameter
        
    def forward(self, inputs, targets):
        ce_loss = nn.CrossEntropyLoss(reduction='none')(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if self.alpha is not None:
            focal_loss = self.alpha[targets] * focal_loss
            
        return focal_loss.mean()

# Usage in training loop:
loss_fct = FocalLoss(alpha=class_weights, gamma=2.0)
```

**Expected Impact**: +5-8% accuracy on minority classes

---

### 🥈 **Priority 2: Better Model Architectures**

#### Option 2A: Larger DeBERTa Models
**Current**: `cross-encoder/nli-deberta-v3-small` (40M params)

**Upgrades**:
1. **DeBERTa-v3-base** (184M params) - Sweet spot for CPU
   ```json
   // config/model_config.json
   "cross_encoder_model": "cross-encoder/nli-deberta-v3-base"
   ```
   **Expected Impact**: +3-5% accuracy
   **Trade-off**: 2-3x slower training

2. **DeBERTa-v3-large** (400M params) - Best accuracy, needs GPU
   ```json
   "cross_encoder_model": "microsoft/deberta-v3-large"
   ```
   **Expected Impact**: +5-8% accuracy
   **Trade-off**: 5-7x slower, high memory usage

3. **RoBERTa-large** (355M params) - Alternative
   ```json
   "cross_encoder_model": "cross-encoder/nli-roberta-large"
   ```
   **Expected Impact**: +4-6% accuracy

#### Option 2B: Ensemble Models
```python
def ensemble_predict(models, claim, context):
    """
    Combine predictions from multiple cross-encoders.
    """
    predictions = []
    for model in models:
        logits = model.predict([(claim, context)])
        predictions.append(logits)
    
    # Average logits
    avg_logits = np.mean(predictions, axis=0)
    return np.argmax(avg_logits)

# Use 3 models:
models = [
    CrossEncoder("cross-encoder/nli-deberta-v3-base"),
    CrossEncoder("cross-encoder/nli-roberta-base"),
    CrossEncoder("cross-encoder/nli-distilroberta-base")
]
```

**Expected Impact**: +4-7% accuracy
**Trade-off**: 3x compute cost

#### Option 2C: Domain-Specific Fine-tuning
```python
# Fine-tune on financial domain corpus first
# Then apply FL training

# Step 1: Pre-train on financial news/reports
# Step 2: Fine-tune on FMD task with FL
```

**Expected Impact**: +5-10% accuracy (if financial corpus available)

---

### 🥉 **Priority 3: Data Augmentation Techniques**

#### Option 3A: Paraphrasing with T5
```bash
pip install transformers sentencepiece
```

```python
from transformers import T5ForConditionalGeneration, T5Tokenizer

def augment_with_paraphrase(claim, num_paraphrases=2):
    """
    Generate paraphrases using T5 model.
    """
    model = T5ForConditionalGeneration.from_pretrained("t5-small")
    tokenizer = T5Tokenizer.from_pretrained("t5-small")
    
    input_text = f"paraphrase: {claim} </s>"
    inputs = tokenizer(input_text, return_tensors="pt", max_length=256, truncation=True)
    
    outputs = model.generate(
        **inputs,
        max_length=256,
        num_return_sequences=num_paraphrases,
        num_beams=5,
        temperature=1.5,
        do_sample=True
    )
    
    paraphrases = [tokenizer.decode(out, skip_special_tokens=True) for out in outputs]
    return paraphrases

# Apply to training data
def augment_training_data(records):
    augmented = []
    for r in records:
        augmented.append(r)  # Original
        
        # Generate 2 paraphrases for minority classes
        if r['label'] == 'nei':  # Undersample class
            paraphrases = augment_with_paraphrase(r['claim'], num_paraphrases=2)
            for para in paraphrases:
                aug_record = r.copy()
                aug_record['claim'] = para
                augmented.append(aug_record)
    
    return augmented
```

**Expected Impact**: +3-5% accuracy
**Trade-off**: Increases training data size 2-3x

#### Option 3B: Back-Translation
```bash
pip install transformers sentencepiece sacremoses
```

```python
from transformers import MarianMTModel, MarianTokenizer

def back_translate(text, source_lang='en', intermediate_lang='de'):
    """
    Translate to intermediate language and back to create paraphrase.
    """
    # English → German
    model_name_en_de = f'Helsinki-NLP/opus-mt-{source_lang}-{intermediate_lang}'
    tokenizer_en_de = MarianTokenizer.from_pretrained(model_name_en_de)
    model_en_de = MarianMTModel.from_pretrained(model_name_en_de)
    
    translated = model_en_de.generate(**tokenizer_en_de(text, return_tensors="pt"))
    german_text = tokenizer_en_de.decode(translated[0], skip_special_tokens=True)
    
    # German → English
    model_name_de_en = f'Helsinki-NLP/opus-mt-{intermediate_lang}-{source_lang}'
    tokenizer_de_en = MarianTokenizer.from_pretrained(model_name_de_en)
    model_de_en = MarianMTModel.from_pretrained(model_name_de_en)
    
    back_translated = model_de_en.generate(**tokenizer_de_en(german_text, return_tensors="pt"))
    return tokenizer_de_en.decode(back_translated[0], skip_special_tokens=True)
```

**Expected Impact**: +3-6% accuracy
**Trade-off**: Slow (requires 2 translation models)

#### Option 3C: Context Shuffling for NEI Class
```python
def generate_nei_negatives(records):
    """
    Create synthetic NEI examples by mismatching claims and contexts.
    """
    augmented = []
    claims = [r['claim'] for r in records]
    contexts = [r['justification'] for r in records]
    
    # Shuffle contexts to create "not enough info" cases
    import random
    shuffled_contexts = contexts.copy()
    random.shuffle(shuffled_contexts)
    
    for i, claim in enumerate(claims):
        if records[i]['label'] == 'nei':
            # Add mismatched context
            aug_record = records[i].copy()
            aug_record['justification'] = shuffled_contexts[i]
            augmented.append(aug_record)
    
    return augmented
```

**Expected Impact**: +2-4% accuracy on NEI class

#### Option 3D: Synonym Replacement (Lightweight)
```bash
pip install nlpaug
```

```python
import nlpaug.augmenter.word as naw

def augment_with_synonyms(text, aug_p=0.3):
    """
    Replace words with synonyms using WordNet.
    """
    aug = naw.SynonymAug(aug_src='wordnet', aug_p=aug_p)
    augmented_text = aug.augment(text)
    return augmented_text

# Apply to training data
for r in train_records:
    if r['label'] == 'nei':
        r['claim'] = augment_with_synonyms(r['claim'])
```

**Expected Impact**: +1-3% accuracy

---

### 🎯 **Priority 4: Advanced Regularization**

#### Option 4A: Early Stopping
```python
def train_with_early_stopping(model, train_loader, val_records, patience=2):
    """
    Stop training if validation accuracy doesn't improve.
    """
    best_val_acc = 0.0
    patience_counter = 0
    
    for epoch in range(10):  # Max 10 epochs
        train_one_epoch_nli(model, train_loader)
        
        val_acc, _, _, _ = evaluate(model, val_records)
        print(f"Epoch {epoch+1}: Val Accuracy = {val_acc:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            # Save best model
            torch.save(model.state_dict(), "best_model.pth")
        else:
            patience_counter += 1
            
        if patience_counter >= patience:
            print(f"🛑 Early stopping at epoch {epoch+1}")
            model.load_state_dict(torch.load("best_model.pth"))
            break
    
    return model
```

**Expected Impact**: +2-4% accuracy (prevents overfitting)

#### Option 4B: Mixup Augmentation
```python
def mixup_data(x, y, alpha=0.2):
    """
    Apply mixup augmentation to inputs.
    """
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size)
    
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    
    return mixed_x, y_a, y_b, lam

# In training loop:
mixed_x, y_a, y_b, lam = mixup_data(inputs, labels)
loss = lam * criterion(outputs, y_a) + (1 - lam) * criterion(outputs, y_b)
```

**Expected Impact**: +2-3% accuracy

#### Option 4C: Learning Rate Scheduling
```python
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

def train_with_lr_schedule(model, train_loader, epochs=3):
    """
    Use cosine annealing with warm restarts.
    """
    optimizer = AdamW(model.parameters(), lr=5e-6)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    
    for epoch in range(epochs):
        train_one_epoch_nli(model, train_loader)
        scheduler.step()
```

**Expected Impact**: +1-3% accuracy

---

## 📋 **Recommended Implementation Plan**

### Phase 1: Quick Wins (1-2 hours)
1. ✅ **Implement class weighting** (already done in `model_improved.py`)
2. Update `fl_client.py` to use `train_one_epoch_nli_weighted`
3. Add early stopping in `fl_server.py`
4. Increase warmup steps to 100 in config

**Expected Improvement**: 47% → 54-57% accuracy

### Phase 2: Medium Effort (2-4 hours)
1. Switch to `cross-encoder/nli-deberta-v3-base` (larger model)
2. Implement SMOTE oversampling in `data_prep.py`
3. Add T5 paraphrasing for NEI class augmentation
4. Tune learning rate with scheduler

**Expected Improvement**: 54-57% → 60-65% accuracy

### Phase 3: Advanced (4-8 hours)
1. Implement ensemble of 3 cross-encoders
2. Add back-translation augmentation
3. Implement focal loss
4. Fine-tune on financial domain corpus (if available)
5. Add mixup augmentation

**Expected Improvement**: 60-65% → 65-70% accuracy

---

## 🎯 **Quick Start: Apply Class Weighting NOW**

**Step 1**: Update `fl_client.py`:
```python
# Replace line importing train_one_epoch_nli
from model_improved import train_one_epoch_nli_weighted, calculate_class_weights

# In train_client function, replace:
# loss = train_one_epoch_nli(model, train_dataloader)
# With:
loss = train_one_epoch_nli_weighted(model, train_dataloader, train_records)
```

**Step 2**: Update `config/model_config.json`:
```json
{
  "cross_encoder_model": "cross-encoder/nli-deberta-v3-base",
  "batch_size": 16,
  "max_length": 256,
  "learning_rate": 5e-6,
  "weight_decay": 0.01,
  "warmup_steps": 100
}
```

**Step 3**: Run FL training:
```bash
python src/fl_server.py
```

**Expected Result**: 54-58% accuracy (from current 47%)

---

## 📊 **Performance Tracking**

| Strategy | Estimated Improvement | Effort | Priority |
|----------|----------------------|--------|----------|
| **Class Weighting** | +5-10% | Low | 🔥 Highest |
| **SMOTE Oversampling** | +8-12% | Medium | 🔥 Highest |
| **Larger Model (base)** | +3-5% | Low | High |
| **Early Stopping** | +2-4% | Low | High |
| **T5 Paraphrasing** | +3-5% | Medium | Medium |
| **Focal Loss** | +5-8% | Medium | Medium |
| **Ensemble Models** | +4-7% | High | Medium |
| **Back-Translation** | +3-6% | High | Low |
| **Mixup** | +2-3% | Medium | Low |

---

## 🚨 **Critical Notes**

1. **Always validate on a held-out set** - Don't just optimize for test accuracy
2. **Check class-wise metrics** - Ensure all classes (support, refute, nei) improve
3. **Monitor training curves** - Watch for overfitting signs
4. **Start simple** - Apply class weighting first, then add complexity
5. **Document changes** - Track which strategies helped most

---

## 💬 **Next Steps**

Choose your path:

**Option A - Quick Fix** (Recommended):
```bash
# Apply class weighting (already implemented)
# Just update fl_client.py and re-run
python src/fl_server.py
```

**Option B - Comprehensive**:
```bash
# Implement SMOTE + larger model + paraphrasing
# Expected: 60-65% accuracy
```

**Option C - Maximum Performance**:
```bash
# Ensemble + all augmentation + focal loss
# Expected: 65-70% accuracy
# Trade-off: 5-10x slower training
```

---

## 📚 **References**

1. SMOTE: Chawla et al. (2002) - Synthetic Minority Over-sampling Technique
2. Focal Loss: Lin et al. (2017) - Focal Loss for Dense Object Detection
3. Mixup: Zhang et al. (2017) - mixup: Beyond Empirical Risk Minimization
4. DeBERTa: He et al. (2021) - DeBERTa: Decoding-enhanced BERT with Disentangled Attention
5. T5 Paraphrasing: Raffel et al. (2020) - Exploring the Limits of Transfer Learning

---

**Questions?** Let me know which strategy you'd like to implement first! 🚀
