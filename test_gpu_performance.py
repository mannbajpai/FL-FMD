"""Quick GPU performance test for Ollama on Windows Server.

Run this FIRST on the GPU server to verify Ollama is using GPU correctly.
"""

import requests
import json
import time
import sys


def test_ollama_connection():
    """Test if Ollama is running."""
    print("🔌 Testing Ollama connection...")
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if response.status_code == 200:
            models = response.json().get("models", [])
            print(f"✅ Ollama is running")
            print(f"   Available models: {len(models)}")
            for model in models:
                print(f"   - {model['name']} ({model['size'] / 1e9:.1f} GB)")
            return True
        else:
            print(f"❌ Ollama returned status {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Cannot connect to Ollama: {e}")
        print(f"\n💡 Solution:")
        print(f"   1. Install Ollama from: https://ollama.com/download/windows")
        print(f"   2. Run: ollama serve")
        print(f"   3. Run: ollama pull llama3.1:8b")
        return False


def test_gpu_generation(model="llama3.1:8b"):
    """Test evidence generation speed."""
    print(f"\n🚀 Testing generation speed with {model}...")
    
    test_prompt = """Generate 2-3 sentences of factual evidence that SUPPORTS this claim.

Claim: Bitcoin's price volatility increased significantly in 2024.

Evidence:"""
    
    print(f"📝 Generating sample evidence...")
    start_time = time.time()
    
    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": model,
                "prompt": test_prompt,
                "stream": False,
                "options": {
                    "temperature": 0.7,
                    "num_predict": 150,
                }
            },
            timeout=60
        )
        
        elapsed = time.time() - start_time
        
        if response.status_code == 200:
            result = response.json()
            evidence = result.get("response", "").strip()
            
            print(f"\n⏱️  Response time: {elapsed:.2f} seconds")
            print(f"\n📄 Generated evidence:")
            print(f"   {evidence[:200]}{'...' if len(evidence) > 200 else ''}")
            
            # Assess performance
            print(f"\n🎯 Performance Assessment:")
            if elapsed < 5:
                print(f"   🟢 EXCELLENT - GPU is working optimally")
                print(f"   Expected time for 4,991 samples: ~{4991 * elapsed / 3600:.1f} hours")
            elif elapsed < 15:
                print(f"   🟡 GOOD - GPU is likely working")
                print(f"   Expected time for 4,991 samples: ~{4991 * elapsed / 3600:.1f} hours")
            elif elapsed < 30:
                print(f"   🟠 MODERATE - GPU may not be fully utilized")
                print(f"   Expected time for 4,991 samples: ~{4991 * elapsed / 3600:.1f} hours")
                print(f"\n   💡 Check GPU usage with: nvidia-smi")
            else:
                print(f"   🔴 SLOW - GPU likely NOT being used")
                print(f"   Expected time for 4,991 samples: ~{4991 * elapsed / 3600:.1f} hours")
                print(f"\n   💡 Troubleshooting:")
                print(f"      1. Verify GPU: nvidia-smi")
                print(f"      2. Check Ollama logs for GPU detection")
                print(f"      3. Reinstall Ollama after installing NVIDIA drivers")
            
            return elapsed
        else:
            print(f"❌ Generation failed with status {response.status_code}")
            return None
            
    except requests.exceptions.Timeout:
        elapsed = time.time() - start_time
        print(f"❌ Timeout after {elapsed:.2f} seconds")
        print(f"\n   💡 This suggests CPU-only mode (very slow)")
        return None
    except Exception as e:
        print(f"❌ Error: {e}")
        return None


def estimate_full_run(sample_time):
    """Estimate time for full evidence generation."""
    if sample_time is None:
        return
    
    total_samples = 4991
    total_seconds = total_samples * sample_time
    total_hours = total_seconds / 3600
    
    print(f"\n📊 Full Run Estimate for {total_samples} samples:")
    print(f"   Total time: {total_hours:.1f} hours ({total_hours/24:.1f} days)")
    
    if total_hours < 5:
        print(f"   ✅ Excellent! Can complete in one session")
    elif total_hours < 24:
        print(f"   ✅ Good! Overnight run will complete")
    elif total_hours < 48:
        print(f"   ⚠️  Will take 1-2 days")
    else:
        print(f"   ❌ Very slow, consider:")
        print(f"      - Using smaller model (llama3.2:3b)")
        print(f"      - Checking GPU drivers")
        print(f"      - Using cloud GPU (RunPod, Paperspace)")


def main():
    print("=" * 70)
    print("🧪 Ollama GPU Performance Test")
    print("=" * 70)
    print()
    
    # Test 1: Connection
    if not test_ollama_connection():
        sys.exit(1)
    
    # Test 2: Generation speed
    sample_time = test_gpu_generation()
    
    if sample_time:
        # Test 3: Estimate full run
        estimate_full_run(sample_time)
        
        print(f"\n" + "=" * 70)
        print(f"✅ All tests passed!")
        print(f"=" * 70)
        print(f"\n🚀 Ready to run: python generate_mocheg_evidence.py")
    else:
        print(f"\n" + "=" * 70)
        print(f"❌ Performance test failed")
        print(f"=" * 70)
        print(f"\n💡 Fix issues above before running evidence generation")
        sys.exit(1)


if __name__ == "__main__":
    main()
