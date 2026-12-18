∎ 2026-12-18: 
- Moved everything from /Virtual_Reality into /Virtual_Reality/proto
- Added optimized VR code that in a nutshell is this:
  A real-time Spatial VR & Desktop Anaglyph 3D Theater (v2) that converts live Windows desktop content—specifically 
  a locally served infinite masonry media wall—into stereoscopic 3D inside SteamVR or a Dubois Anaglyph 3D desktop window/overlay. 
  It uses Depth Anything V2 accelerated by static-bucket TensorRT FP16 and a zero-copy 
  GPU pipeline (DXGI → CUDA → TensorRT → OpenGL) to minimize latency and PCIe traffic.

```text
  [media_server.py] ──HTTP/206──▶ [Chrome: ai_studio_code.html] (Full-color masonry + #262626 borders)
                                              │
                                    DXGI / WGC Screen
                                              ▼
  [capture.py] RapidShot grab_frame() + GpuConverter ──▶ 3-Slot CUDA BGRA Ring (VRAM)
         │                                                      │
         ├─────────────────── (CUDA->GL Interop) ───────────────┤
         │                                                      ▼
         │                                      [depth_worker.py + trt_depth.py]
         │                                       • GPU Masonry Card Slicing (or Best-Fit Single Frame)
         │                                       • Static Card Cache + Aspect-Preserving Pad/Uncrop
         │                                       • TensorRT FP16 Batched Inference (Low-Priority Stream)
         │                                       • Zero-Sync GPU Quantile + Motion-Adaptive Per-Pixel EMA
         │                                                      │
         │                    [gl_interop.py]                   │ FP16 Depth Canvas (VRAM)
         ▼             (cudaMemcpy2DToArrayAsync)               ▼
  GL tex_screen (RGBA8) ◀────────────────────────────────▶ GL depth_tex (R16F)
         │                                                      │
         └──────────▶ [stereo_modes.py: 1-Pass JBU FBO] ◀───────┘  (Snaps AI edges to RGB once per depth update)
                                    │
                  + GPU F.conv1d Scroll-Delta (u_scroll_dy_uv)
                                    ▼
             24-Step Parallax Raymarcher + Disocclusion Dampening
                     ├──▶ [OpenVRBackend] VR Left/Right Eyes + Mirror
                     └──▶ [DesktopAnaglyphBackend] Dubois RC/GM Anaglyph
```

---

### What It Has (Modules & Capabilities)

| Component | Purpose & Key Mechanisms |
| :--- | :--- |
| **`media_server.py` & `ai_studio_code.html`** | Hands-free HTTP/1.1 media server (recursive `video/` + `image/` indexing, non-repeating shuffle bag, `206` byte-range video streaming) paired with an `IntersectionObserver` masonry feed that flushes off-screen media from RAM, auto-scrolls, hides UI (`[U]`), and uses `#262626` borders for clean card detection. |
| **`capture.py`** | Non-blocking background capture via `rapidshot` (`grab_frame()` + `GpuConverter`) into a 3-slot CUDA tensor ring (with automatic CPU `grab()`/`dxcam` fallback), plus Win32 APIs for per-monitor DPI, hardware cursor UV mapping, borderless fullscreen (`[F11]`), click-through overlay (`[F2]`), and `WDA_EXCLUDEFROMCAPTURE`. |
| **`trt_depth.py`** | Exports Depth Anything V2 Small to ONNX (opset 17) and builds/caches hardware-specific **TensorRT FP16** engines per aspect bucket (`Portrait`, `Square`, `Landscape` up to batch 24 + `Fullscreen` batch 1) keyed by `sm_arch` and TRT version. Routes unseen single-window aspects to `best_loaded_bucket` so no mid-playback builds occur. |
| **`depth_worker.py`** | Runs asynchronously on a **lowest-priority CUDA stream** so SteamVR stays smooth. Performs GPU masonry card detection (`detect_masonry_slices_gpu`), skips unchanged static cards (`MAD < 0.0020`), pads cards preserving aspect ratio, normalizes depth on-GPU without `.item()` sync stalls, applies motion-adaptive per-pixel EMA to steady video backgrounds, and computes sub-pixel browser scroll offsets via `F.conv1d` (`[V]`). |
| **`gl_interop.py`** | Zero-copy CUDA↔OpenGL bridge (`cudaGraphicsGLRegisterImage` + `cudaMemcpy2DToArrayAsync`) writing CUDA desktop and FP16 depth tensors directly into OpenGL textures (`GL_RGBA8` & `GL_R16F`). |
| **`stereo_modes.py`** | **1-pass Joint Bilateral Upsampler (`JBU`)** triggered once per depth update, followed by a **24-step raymarcher** with cliff-aware disocclusion blending, feed-masked scroll reprojection, cursor depth projection, and **Dubois Red/Cyan or Green/Magenta** compositing (`[G]`). |
| **`backends.py`, `spatial_rig.py`, `xbox_vr_controls.py`, `main.py`** | Unified **SteamVR** (`OpenVRBackend`) and **Desktop Anaglyph** (`DesktopAnaglyphBackend`) renderers sharing a virtual 3D screen rig: 6-DOF HMD tracking/lock (`[L]`), guarded head-lean faux parallax (`[P]`), Hologram float/sway (`[H]`/`B`), wall/floor/ceiling tilt (`[T]`/`X`), relief/convergence tuning, and full **XInput Xbox controller** bindings. |

---

### What It Utilizes (Tech Stack)

- **Runtime & Environment**: Python 3.12 (`vr3d_v2` Conda env), PyTorch (`cu130`, targeting `sm_86` RTX 3060 and `sm_120` RTX 5060 Ti).
- **AI & Acceleration**: Hugging Face `transformers` (one-time export + PyTorch fallback), `onnx` / `onnxscript`, **TensorRT 10.x FP16** (`execute_async_v3`).
- **GPU Capture & Interop**: `rapidshot[native]` (DXGI / WGC D3D11→CUDA), `cuda-python` (`cuda.bindings.runtime` CUDA↔GL interop).
- **3D Rendering & VR**: `moderngl` (OpenGL 3.3 / GLSL), `pygame`, `openvr` (SteamVR Compositor), `numpy`, Win32 `ctypes` (DPI, XInput, window management).
  
___
OLD/ARCHIVE NOTES:
This is a place for Virtual Reality R&D which eventually might involve porting Light Wave Tech into it. 
Interest began years ago by experimenting with virtual desktop application and using its split screen 
option as a cheap stereoscopic effect on various python experimentations. After several years of hiatus, 
this idea evolved as the understanding of moderngl and shaders grew: as a result 2.5D_vr_main.py was born
among couple of other variations. After yet few months hiatus, another form of experimentation took place
and vr_desktop_phase1.py emerged, followed by vr_desktop_phase2.py which is intended to use depth mapping
to produce stereo separation of the fullscreen windows desktop rendered on both eyes using SteamVR and PSVR2.

∎ Most recent up-to-date main file (2026-12-12): X2_CONTROLLER_002_CROP__vr_desktop_phase2_depth_anything_v2.py

∎ Most recent up-to-date dev-notes-with-functional-code (2026-12-16): 2026-12-16__unified_vr_anaglyph_depth_anything_code_plus_notes.txt
