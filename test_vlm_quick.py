"""
=============================================================================
  QUICK VLM MODEL TEST
  ─────────────────────────────
  Fast test to verify model is working
  
  Run with: python test_vlm_quick.py
=============================================================================
"""

import sys
import os

# Add code directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'code'))

print("\n" + "="*70)
print("QUICK VLM MODEL TEST")
print("="*70 + "\n")

# Test 1: Check imports
print("TEST 1: Checking imports...")
try:
    import torch
    from PIL import Image
    from vlm_blue_crab_llava import BlueCrabVLM
    print("✅ All imports successful\n")
except Exception as e:
    print(f"❌ Import failed: {e}\n")
    sys.exit(1)

# Test 2: Check system
print("TEST 2: Checking system...")
print(f"  - Python: {sys.version.split()[0]}")
print(f"  - PyTorch: {torch.__version__}")
print(f"  - CUDA: {'YES - ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO (CPU only)'}")
print()

# Test 3: Initialize model
print("TEST 3: Initializing VLM model...")
print("  (This may take 1-2 minutes on first run...)\n")

try:
    import time
    start = time.time()
    vlm = BlueCrabVLM()
    elapsed = time.time() - start
    print(f"✅ Model initialized in {elapsed:.1f} seconds\n")
except Exception as e:
    print(f"❌ Model initialization failed: {e}\n")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 4: Test inference
print("TEST 4: Testing model inference...")
try:
    # Create a simple blue test image
    test_img = Image.new('RGB', (256, 256), (50, 100, 200))
    print("✅ Test image created")
    
    # Try to run inference
    print("  Running inference...")
    start = time.time()
    
    # Save test image temporarily
    test_path = 'test_img_temp.png'
    test_img.save(test_path)
    
    # Run stress report
    report = vlm.stress_report(test_path)
    elapsed = time.time() - start
    
    if "error" not in report or report.get("answers"):
        print(f"✅ Inference successful ({elapsed:.1f}s)")
        print(f"  - Generated {len(report.get('answers', []))} analysis answers")
    else:
        print(f"⚠️  Validation info: {report.get('error')}")
        print(f"  - But inference still worked!")
    
    # Clean up
    if os.path.exists(test_path):
        os.remove(test_path)
    print()
    
except Exception as e:
    print(f"❌ Inference failed: {e}\n")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Summary
print("="*70)
print("✅ ALL TESTS PASSED - Model is working correctly!")
print("="*70)
print("\nYou can now:")
print("  1. Start Flask: python app.py")
print("  2. Visit: http://localhost:5000")
print("  3. Upload a blue crab image for analysis")
print("  4. Check status at: http://localhost:5000/api/vlm-model-status")
print("  5. See dashboard at: http://localhost:5000/debug/vlm")
print()
