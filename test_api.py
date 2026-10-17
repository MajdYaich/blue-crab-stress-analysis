import requests
import numpy as np
from PIL import Image

# Create test image (raised claws scenario)
img = Image.new('RGB', (400, 300))
pixels = img.load()
np.random.seed(42)

for i in range(400):
    for j in range(300):
        dist_x = (i - 200) / 200
        dist_y = (j - 150) / 150
        
        if j < 100 and (i < 100 or i > 300):
            r, g, b = 180, 160, 140
        elif (dist_x**2 + dist_y**2) < 0.6:
            r, g, b = 40, 100, 160
        else:
            r, g, b = 140, 140, 135
        
        noise = np.random.randint(-15, 15)
        pixels[i, j] = (max(0, min(255, r + noise)), max(0, min(255, g + noise)), max(0, min(255, b + noise)))

# Save to temp file
img.save('test_crab.jpg')

print("=" * 70)
print("TESTING FLASK API WITH IMPROVED CLAW DETECTION")
print("=" * 70)

# Check what STRESS_QUESTIONS are actually being used
import sys
sys.path.insert(0, r'c:\PFA File\code')
from vlm_blue_crab_llava import STRESS_QUESTIONS
print("\nCurrent STRESS_QUESTIONS being used:")
for i, q in enumerate(STRESS_QUESTIONS, 1):
    print(f"  Q{i}: {q[:60]}...")

# Send to Flask
with open('test_crab.jpg', 'rb') as f:
    files = {'image': ('test_crab.jpg', f, 'image/jpeg')}
    response = requests.post('http://localhost:5000/api/vlm-analysis', files=files)

print(f'\nStatus: {response.status_code}')

if response.status_code == 200:
    data = response.json()
    print(f'Success: {data.get("success")}')
    if 'results' in data:
        for i, result in enumerate(data['results'], 1):
            print(f"\n[Question {i}]")
            print(f"Q: {result['question']}")
            print(f"A: {result['answer']}")
            
    # Check if detection improved
    full_response = str(data)
    if 'défensive' in full_response.lower() and 'levées' in full_response.lower():
        print("\n✅ IMPROVEMENT DETECTED: System correctly identified raised defensive claws!")
    elif 'relaxée' in full_response.lower():
        print("\n❌ ISSUE: System still reporting relaxed claws instead of defensive")
    else:
        print("\n⚠️ INDETERMINATE: Could not clearly determine if improvement is working")
else:
    print(f'Error Response: {response.text}')
