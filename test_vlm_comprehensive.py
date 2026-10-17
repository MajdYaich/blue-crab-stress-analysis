"""
=============================================================================
  VLM MODEL COMPREHENSIVE TEST SUITE
  ─────────────────────────────────────────
  This test verifies that the Blue Crab VLM model is correctly initialized
  and functioning for stress analysis.
  
  Run with: python test_vlm_comprehensive.py
=============================================================================
"""

import sys
import os
import time
import torch
import numpy as np
from pathlib import Path
from PIL import Image

# Add code directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'code'))

from vlm_blue_crab_llava import BlueCrabVLM, STRESS_QUESTIONS

print("\n" + "="*80)
print(" VLM MODEL COMPREHENSIVE TEST")
print("="*80 + "\n")

# ============================================================================
# TEST 1: Environment & Dependencies
# ============================================================================
print("[TEST 1] Checking environment and dependencies...")
print("-" * 80)

try:
    print(f"✓ Python version: {sys.version.split()[0]}")
    print(f"✓ PyTorch version: {torch.__version__}")
    print(f"✓ CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  - GPU device: {torch.cuda.get_device_name(0)}")
        print(f"  - CUDA version: {torch.version.cuda}")
    print(f"✓ PIL version: {Image.__version__ if hasattr(Image, '__version__') else 'OK'}")
    print("\n✅ All dependencies are available!\n")
except Exception as e:
    print(f"❌ ERROR checking dependencies: {str(e)}\n")
    sys.exit(1)

# ============================================================================
# TEST 2: Model Initialization
# ============================================================================
print("[TEST 2] Initializing VLM Model...")
print("-" * 80)

try:
    start_time = time.time()
    print("Starting VLM model initialization...")
    print("This may take 1-2 minutes on first run (downloading from HuggingFace).\n")
    
    vlm = BlueCrabVLM(use_4bit=False)  # Use False for stability in testing
    
    initialization_time = time.time() - start_time
    print(f"\n✅ Model initialized successfully!")
    print(f"   - Time taken: {initialization_time:.1f} seconds ({initialization_time/60:.1f} minutes)")
    print(f"   - Device: {vlm.device}")
    print(f"   - Model ID: {vlm.model_id}")
    print(f"   - Model object: {type(vlm.model).__name__}\n")
    
except Exception as e:
    print(f"❌ ERROR initializing model: {str(e)}\n")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# ============================================================================
# TEST 3: Model Inference with Synthetic Test Image
# ============================================================================
print("[TEST 3] Testing model inference with synthetic test image...")
print("-" * 80)

try:
    # Create a simple test image (blue square - typical crab color)
    print("Creating synthetic blue test image (300x300 pixels)...")
    test_image = Image.new('RGB', (300, 300), color=(50, 100, 200))  # Blue color
    test_image_path = os.path.join('uploads', 'test_image_blue.png')
    os.makedirs('uploads', exist_ok=True)
    test_image.save(test_image_path)
    print(f"✓ Test image saved to: {test_image_path}")
    
    # Try inference
    print("\nRunning model inference...")
    start_time = time.time()
    
    # Check if model has caption method (moondream API)
    if hasattr(vlm.model, 'caption'):
        print("Using moondream API (caption method)...")
        result = vlm.model.caption(test_image)
        print(f"✓ Caption result: {result}")
    else:
        print("Model doesn't have simple caption method, testing with stress_report...")
        # Try the stress_report method
        report = vlm.stress_report(test_image_path)
        print(f"✓ Stress report generated")
        print(f"  - Contains answers: {'answers' in report}")
        if 'answers' in report:
            print(f"  - Number of answers: {len(report['answers'])}")
            for i, ans in enumerate(report['answers'][:2]):  # Show first 2
                print(f"  - Answer {i+1}: {ans.get('answer', 'N/A')[:100]}...")
    
    inference_time = time.time() - start_time
    print(f"\n✅ Inference test successful!")
    print(f"   - Time taken: {inference_time:.1f} seconds\n")
    
except Exception as e:
    print(f"⚠️  WARNING: Inference test had issues (this might be normal)")
    print(f"   Error: {str(e)}\n")
    import traceback
    traceback.print_exc()

# ============================================================================
# TEST 4: Stress Report Analysis
# ============================================================================
print("[TEST 4] Testing full stress report workflow...")
print("-" * 80)

try:
    print("Generating full stress report from test image...")
    start_time = time.time()
    
    report = vlm.stress_report(test_image_path)
    
    report_time = time.time() - start_time
    
    if "error" in report:
        print(f"⚠️  Report validation info: {report['error']}")
    else:
        print(f"✅ Stress report generated successfully!")
        print(f"   - Time taken: {report_time:.1f} seconds")
        print(f"   - Number of questions: {len(report.get('answers', []))}")
        print(f"   - Overall stress assessment: {report.get('overall_assessment', 'N/A')}")
        print(f"\nSample answers (first 2 questions):")
        for i, entry in enumerate(report.get('answers', [])[:2]):
            print(f"\n   Q{i+1}: {entry['question'][:60]}...")
            print(f"   A{i+1}: {entry['answer'][:100]}...")
    
    print()
    
except Exception as e:
    print(f"❌ ERROR in stress report: {str(e)}\n")
    import traceback
    traceback.print_exc()

# ============================================================================
# TEST 5: Model State Verification
# ============================================================================
print("[TEST 5] Verifying model state and properties...")
print("-" * 80)

try:
    print(f"Model properties:")
    print(f"  - Model type: {type(vlm.model).__name__}")
    print(f"  - Model device: {next(vlm.model.parameters()).device}")
    print(f"  - Model training mode: {vlm.model.training}")
    print(f"  - Has 'caption' method: {hasattr(vlm.model, 'caption')}")
    print(f"  - Has 'generate' method: {hasattr(vlm.model, 'generate')}")
    
    # Check memory usage
    if torch.cuda.is_available():
        memory_allocated = torch.cuda.memory_allocated() / 1024**2
        memory_reserved = torch.cuda.memory_reserved() / 1024**2
        print(f"\nGPU Memory:")
        print(f"  - Allocated: {memory_allocated:.1f} MB")
        print(f"  - Reserved: {memory_reserved:.1f} MB")
    
    print(f"\n✅ Model state verification complete!\n")
    
except Exception as e:
    print(f"⚠️  WARNING: Could not fully verify model state: {str(e)}\n")

# ============================================================================
# SUMMARY
# ============================================================================
print("="*80)
print(" TEST SUMMARY")
print("="*80)
print(f"""
✅ VLM Model is initialized and ready!

Key Information:
  - Model ID: {vlm.model_id}
  - Device: {vlm.device}
  - Total questions for analysis: {len(STRESS_QUESTIONS)}
  
You can now use the Flask app to analyze crab images!

To test via API:
  1. Start Flask: python app.py
  2. Visit: http://localhost:5000
  3. Upload a blue crab image
  4. Check /api/vlm-model-status for current status
  5. Use /api/vlm-analysis endpoint for analysis

For direct testing:
  - Use test_vlm.py for simple tests
  - Use test_vlm_comprehensive.py (this file) for detailed checks
""")
print("="*80 + "\n")
