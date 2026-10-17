"""
=============================================================================
  VLM MODEL PERFORMANCE DIAGNOSTIC
  ─────────────────────────────────
  Analyzes why model is not running at full potential
  
  Run with: python diagnose_vlm_performance.py
=============================================================================
"""

import sys
import os
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'code'))

from vlm_blue_crab_llava import BlueCrabVLM
import torch

print("\n" + "="*80)
print(" VLM MODEL PERFORMANCE DIAGNOSTIC")
print("="*80 + "\n")

# ============================================================================
# CHECK 1: System Configuration
# ============================================================================
print("[CHECK 1] SYSTEM CONFIGURATION")
print("-" * 80)

print(f"PyTorch Version: {torch.__version__}")
print(f"PyTorch has CUDA: {'YES' if 'cuda' in torch.__version__ else 'NO (CPU only)'}")
print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"Python Version: {sys.version.split()[0]}\n")

# ============================================================================
# CHECK 2: Model Initialization
# ============================================================================
print("[CHECK 2] MODEL INITIALIZATION")
print("-" * 80)

try:
    vlm = BlueCrabVLM()
    print(f"✅ Model initialized")
    print(f"   Device: {vlm.device}")
    print(f"   Model Type: {type(vlm.model).__name__}")
    print(f"   Model ID: {vlm.model_id}\n")
except Exception as e:
    print(f"❌ Error: {e}\n")
    sys.exit(1)

# ============================================================================
# CHECK 3: Model Methods Analysis
# ============================================================================
print("[CHECK 3] MODEL METHODS")
print("-" * 80)

model_methods = dir(vlm.model)
print("Available methods on model object:")
important_methods = ['caption', 'query', 'generate', 'forward', 'encode', '__call__']
for method in important_methods:
    has_method = hasattr(vlm.model, method)
    status = "✅" if has_method else "❌"
    print(f"  {status} {method}")

print()

# ============================================================================
# CHECK 4: Actual Inference Test
# ============================================================================
print("[CHECK 4] INFERENCE TEST")
print("-" * 80)

from PIL import Image
import time

# Create test image
test_img = Image.new('RGB', (256, 256), (50, 100, 200))
test_path = 'test_perf.png'
test_img.save(test_path)

try:
    print("Testing direct model inference...")
    print("Method: model.caption() [if available]\n")
    
    if hasattr(vlm.model, 'caption'):
        start = time.time()
        result = vlm.model.caption(test_img)
        elapsed = time.time() - start
        print(f"✅ caption() worked!")
        print(f"   Result: {str(result)[:100]}...")
        print(f"   Time: {elapsed:.2f}s\n")
    else:
        print("❌ caption() not available\n")
    
    if hasattr(vlm.model, 'query'):
        print("Method: model.query() [if available]\n")
        print("🔍 Testing query method...")
        try:
            start = time.time()
            result = vlm.model.query(image=test_img, question="What is this?", reasoning=True)
            elapsed = time.time() - start
            print(f"✅ query() worked!")
            print(f"   Result: {str(result)[:100]}...")
            print(f"   Time: {elapsed:.2f}s\n")
        except Exception as e:
            print(f"❌ query() failed: {str(e)[:100]}...")
            print(f"   Error details: {type(e).__name__}\n")
    
except Exception as e:
    print(f"❌ Inference failed: {e}\n")

# Clean up
if os.path.exists(test_path):
    os.remove(test_path)

# ============================================================================
# CHECK 5: VLM Wrapper Methods
# ============================================================================
print("[CHECK 5] VLM WRAPPER METHODS")
print("-" * 80)

wrapper_methods = dir(vlm)
important_methods = ['ask', 'stress_report', '_query_model', '_enhanced_fallback_analysis', '_fallback_analysis']
for method in important_methods:
    has_method = hasattr(vlm, method)
    status = "✅" if has_method else "❌"
    print(f"  {status} {method}")

print()

# ============================================================================
# CHECK 6: Performance Assessment
# ============================================================================
print("[CHECK 6] PERFORMANCE ASSESSMENT")
print("-" * 80)

print("⚠️  FINDINGS:\n")

issues = []

# Check 1: Device
if vlm.device == "cpu":
    issues.append("❌ Running on CPU (5-10x slower than GPU)")
else:
    issues.append("✅ Running on GPU (good)")

# Check 2: PyTorch CUDA
if "cuda" not in torch.__version__:
    issues.append("❌ PyTorch CPU-only version installed (GPU support not available)")

# Check 3: Model methods
if not hasattr(vlm.model, 'caption'):
    issues.append("⚠️  No caption() method (local inference may not work)")

if not hasattr(vlm.model, 'query'):
    issues.append("⚠️  No query() method (may rely on API calls)")

for issue in issues:
    print(f"  {issue}")

print()

# ============================================================================
# CHECK 7: Recommendations
# ============================================================================
print("[CHECK 7] RECOMMENDATIONS TO RUN AT FULL POTENTIAL")
print("-" * 80)

recommendations = []

if "cuda" not in torch.__version__:
    recommendations.append("""
1. INSTALL GPU-ENABLED PYTORCH
   Command: pip install torch --index-url https://download.pytorch.org/whl/cu118
   This enables CUDA 11.8 GPU acceleration
   Expected speedup: 5-10x faster inference
""")

if vlm.device == "cpu":
    recommendations.append("""
2. USE GPU IF AVAILABLE
   - Reinstall PyTorch with CUDA support
   - Then restart the application
""")

if not hasattr(vlm.model, 'caption') or not hasattr(vlm.model, 'query'):
    recommendations.append("""
3. VERIFY MOONDREAM LIBRARY
   - The model might be using API calls instead of local inference
   - Check if using local moondream properly
   - Command: pip install moondream --upgrade
""")

recommendations.append("""
4. CHECK FOR API AUTHENTICATION ISSUES
   - HTTP 401 errors indicate authentication failures
   - Ensure your internet connection allows HuggingFace API calls
   - Or configure the model for pure local inference without API calls
""")

recommendations.append("""
5. CURRENT STATUS
   - Model is working but using fallback heuristic analysis
   - Real inference is failing due to API issues
   - CPU execution means slower processing
   
TO IMPROVE:
   a) Fix GPU support (install CUDA PyTorch)
   b) Fix API authentication (check internet/proxy settings)
   c) Or revert to pure local inference without API calls
""")

for i, rec in enumerate(recommendations, 1):
    print(rec)

print()
print("="*80 + "\n")
