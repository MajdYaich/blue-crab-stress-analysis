"""
=============================================================================
  CRAB IMAGE ANALYSIS TEST
  ─────────────────────────────
  Tests the VLM model on real crab images in the crabs folder
  
  Run with: python test_crabs_analysis.py
=============================================================================
"""

import sys
import os
from pathlib import Path

# Add code directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'code'))

from vlm_blue_crab_llava import BlueCrabVLM, STRESS_QUESTIONS

print("\n" + "="*80)
print(" CRAB IMAGE VLM ANALYSIS TEST")
print("="*80 + "\n")

# Initialize model
print("Initializing VLM model...")
try:
    vlm = BlueCrabVLM()
    print("✅ Model initialized\n")
except Exception as e:
    print(f"❌ Error initializing model: {e}")
    sys.exit(1)

# Find all crab images
crabs_folder = Path("crabs")
if not crabs_folder.exists():
    print(f"❌ Folder '{crabs_folder}' not found!")
    sys.exit(1)

image_files = sorted(list(crabs_folder.glob("*.jpg")) + list(crabs_folder.glob("*.png")) + list(crabs_folder.glob("*.jpeg")))

if not image_files:
    print(f"❌ No images found in '{crabs_folder}' folder!")
    sys.exit(1)

print(f"Found {len(image_files)} crab image(s):\n")
for img in image_files:
    print(f"  - {img.name}")
print()

# Analyze each image
print("="*80)
print(" ANALYZING IMAGES")
print("="*80 + "\n")

for idx, image_path in enumerate(image_files, 1):
    print(f"\n{'─'*80}")
    print(f"IMAGE {idx}/{len(image_files)}: {image_path.name}")
    print(f"{'─'*80}\n")
    
    try:
        print(f"Running stress report analysis...")
        report = vlm.stress_report(str(image_path))
        
        # Check for validation errors
        if "error" in report:
            print(f"⚠️  Validation note: {report['error']}")
        
        # Display results
        print(f"\n📊 ANALYSIS RESULTS:\n")
        
        if "answers" in report:
            answers = report["answers"]
            print(f"Number of questions answered: {len(answers)}\n")
            
            for q_idx, entry in enumerate(answers, 1):
                question = entry.get("question", "N/A")
                answer = entry.get("answer", "N/A")
                
                print(f"Q{q_idx}: {question}")
                print(f"A{q_idx}: {answer}\n")
                print("-" * 76 + "\n")
        
        # Overall assessment
        if "overall_assessment" in report:
            print(f"📋 OVERALL ASSESSMENT:")
            print(f"{report['overall_assessment']}\n")
        
        print(f"✅ Analysis complete for {image_path.name}\n")
        
    except Exception as e:
        print(f"❌ Error analyzing {image_path.name}: {str(e)}")
        import traceback
        traceback.print_exc()

print("\n" + "="*80)
print(" ANALYSIS COMPLETE")
print("="*80)
print(f"\nTested {len(image_files)} crab image(s)")
print("\n✅ All images have been analyzed by the VLM model!")
print("\nReview the answers above to check model quality.\n")
