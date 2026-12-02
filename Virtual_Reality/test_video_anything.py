import time
from pathlib import Path
import numpy as np
import torch
from video_depth_anything.video_depth_stream import VideoDepthAnything

MODEL_CFG = {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]}

# Checks both common local locations automatically
candidates = [
    Path("./models/video_depth_anything_vits.pth"),
    Path("./models/Video-Depth-Anything-Small/video_depth_anything_vits.pth"),
]
weights_path = next((p for p in candidates if p.exists()), None)
if weights_path is None:
    raise FileNotFoundError(f"Could not find video_depth_anything_vits.pth in: {candidates}")

print(f"Loading {weights_path} ...")
state = torch.load(weights_path, map_location="cpu")

dummy_rgb = np.random.randint(0, 255, (480, 1147, 3), dtype=np.uint8)

for size in (224, 168):
    model = VideoDepthAnything(**MODEL_CFG)
    model.load_state_dict(state, strict=True)
    model = model.to("cuda").eval()

    for _ in range(5):
        _ = model.infer_video_depth_one(dummy_rgb, input_size=size, device="cuda", fp32=False)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(40):
        depth = model.infer_video_depth_one(dummy_rgb, input_size=size, device="cuda", fp32=False)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / 40.0
    print(f"VDA-Small Streaming (input_size={size} -> {depth.shape[1]}x{depth.shape[0]}): {ms:.2f} ms ({1000.0/ms:.1f} FPS)")

    del model
    torch.cuda.empty_cache()