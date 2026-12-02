2026-12-02 phase2_research: currently running the v1 and using it through PSVR2 while writing this.
Here are the research notes for the v2 before implementation and testing steps.

Initial steps taken to test v1 which run butter smooth as a "one shotted" python code.

```
(light_wave_tech) S:\light_wave_tech\TOOLS\VR>pip install rapidshot
Collecting rapidshot
  Downloading rapidshot-2.8.0-py3-none-any.whl.metadata (53 kB)
Requirement already satisfied: numpy>=1.19.0 in f:\deep_learning_local\anaconda\envs\light_wave_tech\lib\site-packages (from rapidshot) (2.2.6)
Collecting comtypes>=1.1.0 (from rapidshot)
  Downloading comtypes-1.5.0-py3-none-any.whl.metadata (7.6 kB)
Downloading rapidshot-2.8.0-py3-none-any.whl (384 kB)
Downloading comtypes-1.5.0-py3-none-any.whl (325 kB)
Installing collected packages: comtypes, rapidshot
Successfully installed comtypes-1.5.0 rapidshot-2.8.0

(light_wave_tech) S:\light_wave_tech\TOOLS\VR>python vr_desktop_phase1.py.txt
pygame-ce 2.5.7 (SDL 2.32.10, Python 3.10.20)
Traceback (most recent call last):
  File "S:\light_wave_tech\TOOLS\VR\vr_desktop_phase1.py.txt", line 113, in <module>
    import openvr
ModuleNotFoundError: No module named 'openvr'

(light_wave_tech) S:\light_wave_tech\TOOLS\VR>pip install openvr
Collecting openvr
  Using cached openvr-2.12.1401-py3-none-any.whl.metadata (2.6 kB)
Using cached openvr-2.12.1401-py3-none-any.whl (2.0 MB)
Installing collected packages: openvr
Successfully installed openvr-2.12.1401

(light_wave_tech) S:\light_wave_tech\TOOLS\VR>python vr_desktop_phase1.py.txt
pygame-ce 2.5.7 (SDL 2.32.10, Python 3.10.20)
Captured Monitor[0]: 3440x1440 at (0, 0) | Backend: rapidshot
SteamVR Render Target Per Eye: 4684x4780
```

___

Great to hear Phase 1 is working smoothly—especially holding steady alongside **MPC + SVP 4K interpolation** and PSVR2's high render target.

Moving into **Phase 2**, the biggest engineering goal is keeping that exact smoothness intact: AI depth inference must never stall your 90Hz/120Hz VR compositor or starve SVP's GPU compute.

---

### 1. Where to Download the Models (and Which One to Test First)

Because you are running **MPC + SVP + ~4000×4000 per-eye VR** simultaneously, start with a **Small (`ViT-S`, ~25M parameters)** model at a 21:9-aligned resolution (`518×224` or `392×168`—both are multiples of the ViT patch size `14`).

#### Option A: Start Here — **Depth Anything V2 Small** (~99 MB)
Fastest to get running, lowest VRAM/compute overhead, and native Hugging Face `transformers` or ONNX support.
* **Easiest (Auto-downloads via PyTorch/`transformers`, no repo cloning):**
  * Hugging Face model: [`depth-anything/Depth-Anything-V2-Small-hf`](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf)
* **Official PyTorch Checkpoint (`depth_anything_v2_vits.pth`, 99.2 MB):**
  * Hugging Face weights: [`depth-anything/Depth-Anything-V2-Small`](https://huggingface.co/depth-anything/Depth-Anything-V2-Small)
  * GitHub repo: [`DepthAnything/Depth-Anything-V2`](https://github.com/DepthAnything/Depth-Anything-V2)
* **Pre-exported ONNX (if you want ONNX Runtime CUDA / TensorRT without PyTorch):**
  * Hugging Face ONNX: [`onnx-community/depth-anything-v2-small-ONNX`](https://huggingface.co/onnx-community/depth-anything-v2-small-ONNX) (or single-file `depth_anything_v2_vits.onnx` in [`kanwei/Env_GPU`](https://huggingface.co/kanwei/Env_GPU))

#### Option B: Newer & Sharper Geometry — **Depth Anything 3 Small (`DA3-SMALL`, ~96 MB)**
Released in late 2025, DA3 produces cleaner object silhouettes and sharper edge separation than V2 Small at roughly the same size.
* Hugging Face weights: [`depth-anything/DA3-SMALL`](https://huggingface.co/depth-anything/DA3-SMALL)
* Official GitHub repo: [`ByteDance-Seed/Depth-Anything-3`](https://github.com/ByteDance-Seed/Depth-Anything-3)
* Community ONNX export/scripts: [`devin-lai/Depth-Anything-3-Onnx`](https://github.com/devin-lai/Depth-Anything-3-Onnx)

#### Option C: Best Temporal Stability for Movies — **Video Depth Anything Small**
Designed specifically for video using temporal attention so depth doesn't "flicker" or breathe between frames. It uses more GPU compute than single-frame Small, so test Option A first to measure your GPU headroom alongside SVP.
* Hugging Face weights: [`depth-anything/Video-Depth-Anything-Small`](https://huggingface.co/depth-anything/Video-Depth-Anything-Small)
* Official GitHub repo: [`DepthAnything/Video-Depth-Anything`](https://github.com/DepthAnything/Video-Depth-Anything)

---

### 2. Quick GPU Headroom Check (Run Before Writing Phase 2)

Before integrating into the VR loop, you can test how fast **Depth Anything V2 Small** runs on your GPU *while* SteamVR + MPC+SVP are open:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install transformers accelerate
```

```python
import time
import torch
from transformers import AutoModelForDepthEstimation

# Auto-downloads ~99 MB from Hugging Face on first run
model = AutoModelForDepthEstimation.from_pretrained(
    "depth-anything/Depth-Anything-V2-Small-hf",
    torch_dtype=torch.float16,
).cuda().eval()

# 518x224 matches 3440x1440 (21:9) and is a multiple of patch size 14
# If GPU is tight alongside SVP, test (1, 3, 168, 392)
dummy = torch.randn(1, 3, 224, 518, device="cuda", dtype=torch.float16)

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
```

* If this reports **2–6 ms**, you can run live depth at 60–120+ FPS seamlessly.
* If SVP + PSVR2 push it higher (say 10–15 ms), simply drop the input tensor to `(1, 3, 168, 392)` or export to **TensorRT FP16**—because the depth thread is asynchronous, even 45–60 Hz depth updates feel completely smooth inside a 90/120 Hz VR loop.

---

### 3. How Phase 2 Will Look Architecturally

Instead of modifying the Phase 1 render loop to wait on AI inference, Phase 2 adds **one extra async thread** and **one small `518×224` texture** (`tex_depth`):

```
[DXGI Capture Thread] ──(3440x1440 BGRA)──► [OpenGL tex_screen] (when screen changes)
         │
         ├──► [1-Slot Mailbox (518x224)] ──► [Async GPU Depth Thread]
         │                                     ├─ FP16 Depth Anything V2/3
         │                                     ├─ Temporal EMA smoothing (stops flicker)
         │                                     └─► [OpenGL tex_depth (518x224 R8/R16F)]
         │
[VR Render Thread @ 90/120Hz] ◄──────────────┘
  └─ 6-Step Heightfield Raymarch Shader + Depth-Matched Cursor + [D] 2D/3D Toggle
```

#### Three Key Upgrades Over the Old `2.5D_vr_main.py` Shader

1. **Zero-Copy Downscale via `rapidshot.GpuConverter` (Optional Optimization):**
   Right now `DesktopCapturer` grabs a NumPy frame. In Phase 2, `rapidshot`'s `grab_frame()` + `GpuConverter` can downscale the `3440×1440` DXGI texture straight on the GPU into a `(1, 3, 224, 518)` FP16 PyTorch tensor (`to_torch()`) without sending a 20 MB resize workload through the CPU.

2. **Temporal + Edge Smoothing on the Depth Map:**
   Single-frame depth models can flicker slightly on compressed YouTube or dark movie scenes, and sharp depth jumps can look jagged at `518×224`. In the depth worker:
   * Normalize depth smoothly using an **EMA of the scene's min/max bounds** (so scene cuts adapt cleanly without brightness-style pulsing).
   * Blend frames with **`depth = 0.75 * curr + 0.25 * prev`** (higher weight when a scene cut is detected) and apply a tiny 3×3 / 5×5 box or Gaussian blur so foreground edges transition cleanly.

3. **True 6-Step Heightfield Raymarching (Replaces the Single-Tap Brightness Shift):**
   A single UV offset (`fake_3d_uv = uv - offset`) causes foreground objects to smear/tear over the background. Because the Phase 1 shader already computes the ray in the virtual monitor's local coordinate system (`scr_ro`, `scr_rd`), raymarching a 3D heightfield on the screen plane takes only ~10 lines of GLSL and stays very fast even at `4000×4000` per eye:

   ```glsl
   // Depth Anything outputs inverse depth (1.0 = closest foreground, 0.0 = farthest background)
   // Step ray from front relief (+depth/2) to back relief (-depth/2) along the true 3D ray:
   // hit_xy(z) = hit_xy(0) + (scr_rd.xy / scr_rd.z) * z
   vec2 uv_slope = vec2(
       (scr_rd.x / scr_rd.z) / (2.0 * u_screen_half_size.x),
      -(scr_rd.y / scr_rd.z) / (2.0 * u_screen_half_size.y)
   );

   const int STEPS = 8;
   float z_top =  0.5 * u_depth_strength;
   float z_bot = -0.5 * u_depth_strength;
   float dz = (z_top - z_bot) / float(STEPS);

   vec2 final_uv = uv;
   float prev_diff = -1.0;

   for (int i = 0; i <= STEPS; i++) {
       float z = z_top - float(i) * dz;
       vec2 test_uv = clamp(uv + uv_slope * z, 0.0, 1.0);
       float surface_z = (texture(tex_depth, test_uv).r - 0.5) * u_depth_strength;
       float diff = z - surface_z;
       if (diff <= 0.0) {
           // Linear interpolation between last step above surface and first step below
           float w = (prev_diff > 0.0) ? (prev_diff / (prev_diff - diff)) : 1.0;
           float hit_z = (z + dz) - w * dz;
           final_uv = clamp(uv + uv_slope * hit_z, 0.0, 1.0);
           break;
       }
       prev_diff = diff;
   }
   color = texture(tex_screen, final_uv).rgb;
   ```

4. **Desktop Usability Controls (`D`, `[`, `]`):**
   * **`D` key:** Instant toggle between **Phase 1 flat desktop** (for reading small text / coding / browsing) and **Phase 2 live 3D depth** (for MPC+SVP movies, YouTube, photos, or games).
   * **`[` / `]` keys:** Adjust `u_depth_strength` live (e.g., `0.00` to `0.15` meters of relief) so you can dial in comfortable convergence for any movie.
   * **Depth-Aware Cursor:** Sampling `tex_depth` at `u_cursor_uv` shifts the rendered pointer onto the same 3D plane as whatever window or video element you're hovering over, preventing double-vision when moving the mouse over 3D scenes.

---

### Suggested Next Step

Run the ~25-line **benchmark snippet** above while watching a 4K SVP video in MPC through your Phase 1 PSVR2 viewer. Let me know what **GPU you have**, the **ms/FPS** you get at `518×224` (and `392×168`), and whether you'd prefer **PyTorch (`transformers`)** or **ONNX Runtime**—and we can build the full Phase 2 script cleanly on top of your working Phase 1 code.
