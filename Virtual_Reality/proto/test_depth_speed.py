# pip install transformers accelerate
"""
Depth Anything V2 Small (518x224 FP16): 30.00 ms (33.3 FPS)
"""

import time
import torch
from transformers import AutoModelForDepthEstimation

# Auto-downloads ~99 MB from Hugging Face on first run
model = AutoModelForDepthEstimation.from_pretrained(
    "depth-anything/Depth-Anything-V2-Small-hf",
    dtype=torch.float16,
).cuda().eval()

# 518x224 matches 3440x1440 (21:9) and is a multiple of patch size 14
# If GPU is tight alongside SVP, test (1, 3, 168, 392)
#dummy = torch.randn(1, 3, 224, 518, device="cuda", dtype=torch.float16)
dummy = torch.randn(1, 3, 168, 392, device="cuda", dtype=torch.float16)

with torch.no_grad():
    for _ in range(10):  # warmup
        _ = model(pixel_values=dummy)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(100):
        out = model(pixel_values=dummy).predicted_depth
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / 100.0

print(f"Depth Anything V2 Small (518x224 FP16): {ms:.2f} ms ({1000.0/ms:.1f} FPS)")