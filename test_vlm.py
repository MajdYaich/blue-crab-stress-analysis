import sys
sys.path.insert(0, 'code')
from vlm_blue_crab_llava import BlueCrabVLM
from PIL import Image
import time

print("[TEST] Loading model...")
start = time.time()
vlm = BlueCrabVLM()
elapsed = time.time() - start
print(f"[TEST] Model loaded in {elapsed:.1f}s")

print("[TEST] Creating test image...")
test_image = Image.new('RGB', (300, 300), color=(50, 100, 200))

print("[TEST] Running test question...")
result = vlm.ask(test_image, "What is in this image?")
print(f"[TEST] Result type: {type(result)}")
print(f"[TEST] Result: {result[:100]}...")
print(f"[TEST] Done!")



