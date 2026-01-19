import torch
import torchvision.transforms as T
from PIL import Image, ImageDraw
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'RT-DETR', 'rtdetr_pytorch'))

from src.core import YAMLConfig

# Load config and checkpoint
cfg = YAMLConfig('rtdetr_config/rtdetr_r18_license_plate.yml', resume='RTDETR_outputs/rtdetr_r18_license_plate/checkpoint.pth')
checkpoint = torch.load('RTDETR_outputs/rtdetr_r18_license_plate/checkpoint.pth', map_location='cpu')

# Load model state
if 'ema' in checkpoint:
    state = checkpoint['ema']['module']
else:
    state = checkpoint['model']

cfg.model.load_state_dict(state)

# Create deployed model
model = cfg.model.deploy()
postprocessor = cfg.postprocessor.deploy()
model.eval()

# Load and transform image
img_pil = Image.open('dataset/images/val/video4_3860.jpg').convert('RGB')
w, h = img_pil.size
orig_size = torch.tensor([w, h])[None]

transforms = T.Compose([
    T.Resize((640, 640)),
    T.ToTensor(),
])
img_tensor = transforms(img_pil)[None]

# Run inference
with torch.no_grad():
    outputs = model(img_tensor)
    outputs = postprocessor(outputs, orig_size)
    labels, boxes, scores = outputs

print("=" * 60)
print("RT-DETR Inference Debug Output")
print("=" * 60)
print(f"\nImage size: {w} x {h}")
print(f"Number of detections: {len(scores[0])}")
print(f"\nScores: {scores[0]}")
print(f"\nBoxes shape: {boxes[0].shape}")
print(f"Boxes: {boxes[0]}")
print(f"\nLabels: {labels[0]}")

# Filter by threshold
threshold = 0.3
valid_indices = scores[0] > threshold
print(f"\nDetections above {threshold} threshold: {valid_indices.sum().item()}")

if valid_indices.sum() > 0:
    print("\nValid detections:")
    for i, (score, box, label) in enumerate(zip(scores[0][valid_indices], boxes[0][valid_indices], labels[0][valid_indices])):
        print(f"  Detection {i+1}: score={score:.3f}, box={box.tolist()}, label={label.item()}")
else:
    print("\n⚠ WARNING: No detections above threshold!")
    print(f"Max score: {scores[0].max().item() if len(scores[0]) > 0 else 'N/A'}")
