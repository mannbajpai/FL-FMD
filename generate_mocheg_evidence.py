"""Generate evidence ONLY for Mocheg samples (those without evidence).

This script processes only the samples that need LLM generation,
making it more efficient and less prone to timeouts.
"""

import json
import os
import requests
import time
from tqdm import tqdm


def generate_evidence_ollama(claim: str, label: str, justification: str, model: str = "llama3.1:8b", max_retries: int = 3) -> str:
    """Generate evidence using Ollama with retry logic."""
    # Create prompt based on label
    if label == "support":
        instruction = "Generate 2-3 sentences of factual evidence that SUPPORTS this claim."
    elif label == "refute":
        instruction = "Generate 2-3 sentences of factual evidence that REFUTES this claim."
    else:  # nei
        instruction = "Explain in 2-3 sentences why there is NOT ENOUGH INFORMATION to verify this claim."
    
    prompt = f"""{instruction}

Claim: {claim}

Evidence:"""
    
    for attempt in range(max_retries):
        try:
            response = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.7,
                        "num_predict": 150,
                    }
                },
                timeout=120  # Increased to 2 minutes for CPU fallback
            )
            
            if response.status_code == 200:
                result = response.json()
                evidence = result.get("response", "").strip()
                return evidence
            else:
                print(f"\n⚠️  Status {response.status_code}, retrying...")
                time.sleep(2 ** attempt)  # Exponential backoff
                
        except requests.exceptions.Timeout:
            if attempt < max_retries - 1:
                print(f"\n⚠️  Timeout, retry {attempt + 1}/{max_retries}...")
                time.sleep(2 ** attempt)
            else:
                print(f"\n❌ Max retries reached, using fallback")
                return justification[:200] if justification else ""
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"\n⚠️  Error: {e}, retrying...")
                time.sleep(2 ** attempt)
            else:
                print(f"\n❌ Max retries reached: {e}")
                return justification[:200] if justification else ""
    
    return ""


def main():
    """Process only samples without evidence."""
    print("🚀 Mocheg Evidence Generation")
    print("=" * 60)
    
    # Load augmented data
    input_file = "data/merged/augmented_train.json"
    output_file = "data/merged/augmented_train_with_evidence_full.json"
    checkpoint_file = "data/merged/mocheg_evidence_checkpoint.json"
    
    print(f"📂 Loading: {input_file}")
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"📊 Total samples: {len(data)}")
    
    # Filter samples without evidence
    samples_without_evidence = []
    samples_with_evidence = []
    
    for idx, item in enumerate(data):
        if item.get("evidence", "").strip():
            samples_with_evidence.append(item)
        else:
            item['_original_index'] = idx
            samples_without_evidence.append(item)
    
    print(f"✅ Samples with evidence: {len(samples_with_evidence)}")
    print(f"🔍 Samples needing evidence: {len(samples_without_evidence)}")
    
    # Load checkpoint if exists
    start_idx = 0
    processed_samples = {}
    
    if os.path.exists(checkpoint_file):
        print(f"\n📂 Found checkpoint, loading...")
        with open(checkpoint_file, 'r', encoding='utf-8') as f:
            checkpoint = json.load(f)
            start_idx = checkpoint.get("last_index", 0)
            processed_samples = checkpoint.get("processed", {})
            print(f"   Resuming from sample {start_idx}/{len(samples_without_evidence)}")
    
    # Process samples
    print(f"\n🤖 Generating evidence with Ollama Llama 3.1 8B...")
    
    # Estimate based on hardware
    print(f"⏱️  Estimated time:")
    print(f"   - With GPU: ~{(len(samples_without_evidence) - start_idx) * 3 / 3600:.1f} hours")
    print(f"   - With CPU: ~{(len(samples_without_evidence) - start_idx) * 90 / 3600:.1f} hours")
    print()
    
    start_time = time.time()
    success_count = 0
    fallback_count = 0
    
    for idx in tqdm(range(start_idx, len(samples_without_evidence)), 
                    desc="Processing", initial=start_idx, total=len(samples_without_evidence)):
        item = samples_without_evidence[idx]
        claim = item.get("claim", "")
        label = item.get("label", "")
        justification = item.get("justification", "")
        
        # Generate evidence
        evidence = generate_evidence_ollama(claim, label, justification)
        
        # Track success/fallback
        if evidence and len(evidence) > 50:
            success_count += 1
        else:
            fallback_count += 1
            evidence = justification[:200] if justification else claim[:200]
        
        # Store in processed dict
        orig_idx = item['_original_index']
        processed_samples[str(orig_idx)] = {
            "evidence": evidence,
            "evidence_source": "llama3.1_8b" if success_count > fallback_count else "justification_fallback"
        }
        
        # Save checkpoint every 100 samples (more frequent for GPU speed)
        if (idx + 1) % 100 == 0:
            elapsed = time.time() - start_time
            speed = (idx + 1 - start_idx) / elapsed
            remaining = len(samples_without_evidence) - idx - 1
            eta_seconds = remaining / speed if speed > 0 else 0
            eta_hours = eta_seconds / 3600
            
            print(f"\n📊 Checkpoint {idx + 1}/{len(samples_without_evidence)}")
            print(f"   Speed: {speed:.2f} samples/s")
            print(f"   ETA: {eta_hours:.1f} hours")
            print(f"   Success: {success_count}, Fallback: {fallback_count}")
            
            with open(checkpoint_file, 'w', encoding='utf-8') as f:
                json.dump({
                    "last_index": idx + 1,
                    "processed": processed_samples,
                    "stats": {
                        "success": success_count,
                        "fallback": fallback_count,
                        "speed": speed,
                        "elapsed_seconds": elapsed
                    }
                }, f, ensure_ascii=False)
        
        # Small delay to avoid overwhelming Ollama
        time.sleep(0.05)
    
    # Save final checkpoint
    with open(checkpoint_file, 'w', encoding='utf-8') as f:
        json.dump({
            "last_index": len(samples_without_evidence),
            "processed": processed_samples
        }, f, ensure_ascii=False)
    
    # Merge results back into original dataset
    print(f"\n📝 Merging results...")
    final_data = []
    
    for idx, item in enumerate(data):
        if str(idx) in processed_samples:
            # Add generated evidence
            item["evidence"] = processed_samples[str(idx)]["evidence"]
            item["evidence_source"] = processed_samples[str(idx)]["evidence_source"]
        final_data.append(item)
    
    # Save final dataset
    print(f"💾 Saving: {output_file}")
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(final_data, f, indent=2, ensure_ascii=False)
    
    # Remove checkpoint
    if os.path.exists(checkpoint_file):
        os.remove(checkpoint_file)
    
    # Statistics
    with_evidence = sum(1 for item in final_data if item.get("evidence", "").strip())
    generated = sum(1 for v in processed_samples.values() if v["evidence_source"] == "llama3.1_8b")
    
    print(f"\n" + "=" * 60)
    print(f"✅ COMPLETE!")
    print(f"=" * 60)
    print(f"📊 Total samples: {len(final_data)}")
    print(f"📝 Samples with evidence: {with_evidence} ({with_evidence/len(final_data)*100:.1f}%)")
    print(f"✨ Evidence generated: {generated}")
    print(f"\n📁 Output: {output_file}")
    print(f"\n🎯 Next: Create FL client splits")
    print(f"   python create_llm_splits.py --full")


if __name__ == "__main__":
    main()
