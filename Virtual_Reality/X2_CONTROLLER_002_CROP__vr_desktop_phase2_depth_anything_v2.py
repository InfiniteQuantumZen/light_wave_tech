# xbox controller + tilt https://aistudio.google.com/prompts/1a2DF2j6awdKaYsgk2zKvnilq4aFuVyLX

import ctypes
import ctypes.wintypes
import threading
import time
import sys
import os
import numpy as np
import pygame
import moderngl
import openvr
import openvr.error_code
import torch
import torch.nn.functional as F
from transformers import AutoModelForDepthEstimation, AutoImageProcessor

from xbox_vr_controls import XboxController

# Prefer rapidshot; fallback to dxcam
try:
    import rapidshot as dx_cap
    USING_RAPIDSHOT = True
except ImportError:
    import dxcam as dx_cap
    USING_RAPIDSHOT = False

# ==========================================
# 1. CONFIGURATION
# ==========================================
MONITOR_INDEX = 0
SCREEN_DISTANCE_M = 2.0
SCREEN_WIDTH_M = 3.10
SCREEN_HEIGHT_OFFSET_M = 1.45
MIRROR_SIZE = (960, 402)

# Guardrailed HMD-driven parallax boost (0.0 = strictly physical only)
HEAD_LEAN_PARALLAX   = 0.30   # Amplifies leaning left/right/up/down (safe max ~0.30)
HEAD_TURN_PARALLAX   = 0.12   # Gentle faux-3D peek when turning/tilting head while seated (safe max ~0.15)
HEAD_Z_FORWARD_BOOST = 0.75   # Max +75% radial/parallax expansion when leaning forward (1.75x)
HEAD_Z_BACK_REDUCE   = 0.45   # Max -45% reduction when leaning back (0.55x, never hits 0)
HEAD_Z_RELIEF_BOOST  = 0.25   # Subtle depth-strength boost when leaning in (+25% / -15%)

# Hologram / Aliveness mode ([B] on Xbox, [H] on keyboard)
HOLO_YAW_DEG   = 3.5          # Gentle horizontal plane swivel (degrees)
HOLO_PITCH_DEG = 2.2          # Gentle vertical plane nod (degrees)
HOLO_SWAY_M    = 0.035        # Gentle left/right float (meters)
HOLO_BOB_M     = 0.025        # Gentle up/down float (meters)
HOLO_PARALLAX  = 0.16         # Synced faux-parallax sweep across depth-mapped region
HOLO_SPEED     = 0.75         # Base cycle speed (rad/s; ~8.4s smooth loop)

# Local folder path OR Hugging Face model ID (already cached locally)
#DEPTH_MODEL_PATH = "depth-anything/Depth-Anything-V2-Small-hf" # SMALL  (~25M params, ~99 MB)
#DEPTH_MODEL_PATH = "depth-anything/Depth-Anything-V2-Base-hf"  # MEDIUM (~97.5M params, ~390 MB)
#DEPTH_MODEL_PATH = "depth-anything/Depth-Anything-V2-Large-hf" # LARGE  (~335M params, ~1.34 GB)

DEPTH_MODEL_PATH = r"S:\light_wave_tech\TOOLS\VR\models\depth_anything\v2\small"   # SMALL  (~25M params, ~99 MB)
#DEPTH_MODEL_PATH = r"S:\light_wave_tech\TOOLS\VR\models\depth_anything\v2\medium"  # MEDIUM (~97.5M params, ~390 MB)
#DEPTH_MODEL_PATH = r"S:\light_wave_tech\TOOLS\VR\models\depth_anything\v2\large" # LARGE  (~335M params, ~1.34 GB)


CROP_ENABLED = True
CROP_ASPECT = 4.0 / 3.0
CROP_HEIGHT_FRAC = 1.0  # e.g. 1.0 = full 1440px height (1920x1440 center); 0.85 if leaving taskbar/titlebar

# 4:3 multiples of 14
DEPTH_PRESETS = [
#    ("4:3 Ultra (1484x1288)", (1484, 1288)),
#    ("4:3 Ultra (1344x1148)", (1344, 1148)),
#    ("4:3 Ultra (1064x868)", (1064, 868)),
#    ("4:3 Ultra (924x728)", (924, 728)),

    ("4:3 Ultra (784x588)", (784, 588)),
#    ("4:3 Native (686x518)", (686, 518)),
#    ("4:3 Balanced (588x448)", (588, 448)),
]

INITIAL_PRESET_IDX = 0
INITIAL_DEPTH_ENABLED = True
INITIAL_DEPTH_STRENGTH = 0.20 #0.06   # Meters of 3D relief ([ / ] or D-pad adjust live)
MAX_DEPTH_STRENGTH = 0.25
MAX_DEPTH_FPS = 0.0                   # 0.0 = uncapped; set e.g. 30.0 to cap GPU load on RTX 3060

def compute_center_crop_uv(w, h, crop_aspect=4.0/3.0, scale=1.0):
    mon_aspect = w / float(h)
    if mon_aspect >= crop_aspect:
        ch = scale
        cw = scale * (crop_aspect / mon_aspect)
    else:
        cw = scale
        ch = scale * (mon_aspect / crop_aspect)
    return (0.5 - 0.5 * cw, 0.5 - 0.5 * ch, 0.5 + 0.5 * cw, 0.5 + 0.5 * ch)

# ==========================================
# 2. WIN32 HELPERS (DPI, CURSOR, CAPTURE EXCLUSION)
# ==========================================
user32 = ctypes.windll.user32
WDA_EXCLUDEFROMCAPTURE = 0x00000011
CURSOR_SHOWING = 0x00000001

def enable_per_monitor_dpi():
    try:
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            user32.SetProcessDPIAware()

class POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

class RECT(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.c_long),
        ("top", ctypes.c_long),
        ("right", ctypes.c_long),
        ("bottom", ctypes.c_long),
    ]

class CURSORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", ctypes.wintypes.DWORD),
        ("flags", ctypes.wintypes.DWORD),
        ("hCursor", ctypes.wintypes.HANDLE),
        ("ptScreenPos", POINT),
    ]

class MONITORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", ctypes.wintypes.DWORD),
        ("rcMonitor", RECT),
        ("rcWork", RECT),
        ("dwFlags", ctypes.wintypes.DWORD),
    ]

def get_monitor_rect(index=0):
    monitors = []
    MONITORENUMPROC = ctypes.WINFUNCTYPE(
        ctypes.c_int, ctypes.wintypes.HMONITOR, ctypes.wintypes.HDC,
        ctypes.POINTER(RECT), ctypes.wintypes.LPARAM
    )

    def callback(hmon, hdc, lprect, lparam):
        mi = MONITORINFO()
        mi.cbSize = ctypes.sizeof(MONITORINFO)
        if user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            r = mi.rcMonitor
            monitors.append((r.left, r.top, r.right - r.left, r.bottom - r.top, mi.dwFlags))
        return 1

    user32.EnumDisplayMonitors(None, None, MONITORENUMPROC(callback), 0)
    monitors.sort(key=lambda m: (m[4] & 1) == 0)
    if 0 <= index < len(monitors):
        left, top, w, h, _ = monitors[index]
        return left, top, w, h
    return 0, 0, user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)

def get_cursor_uv(mon_left, mon_top, mon_w, mon_h):
    ci = CURSORINFO()
    ci.cbSize = ctypes.sizeof(CURSORINFO)
    if user32.GetCursorInfo(ctypes.byref(ci)) and (ci.flags & CURSOR_SHOWING):
        u = (ci.ptScreenPos.x - mon_left) / float(mon_w)
        v = (ci.ptScreenPos.y - mon_top) / float(mon_h)
        if 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0:
            return (u, v), 1.0
    return (-1.0, -1.0), 0.0

def exclude_window_from_capture(hwnd):
    try:
        user32.SetWindowDisplayAffinity(ctypes.wintypes.HWND(hwnd), WDA_EXCLUDEFROMCAPTURE)
    except Exception as e:
        print(f"Warning: Could not set display affinity: {e}")

# ==========================================
# 3. ASYNC PYTORCH DEPTH WORKER
# ==========================================
class DepthWorker:
    def __init__(self, model_path, infer_size, crop_uv=(0.0, 0.0, 1.0, 1.0)):
        self.infer_w, self.infer_h = infer_size
        self.crop_uv = crop_uv
        self.enabled = INITIAL_DEPTH_ENABLED
        self.running = True

        self.in_lock = threading.Lock()
        self.pending_bgr = None
        self.frame_event = threading.Event()

        self.out_lock = threading.Lock()
        self.latest_depth = None
        self.latest_size = infer_size
        self.depth_fps = 0.0

        print(f"Loading local depth model: {model_path} ...")
        try:
            self.model = AutoModelForDepthEstimation.from_pretrained(
                model_path, dtype=torch.float16, local_files_only=True
            )
            processor = AutoImageProcessor.from_pretrained(model_path, local_files_only=True)
        except OSError:
            print("Not found in local cache, downloading from Hugging Face...")
            self.model = AutoModelForDepthEstimation.from_pretrained(
                model_path, dtype=torch.float16
            )
            processor = AutoImageProcessor.from_pretrained(model_path)

        self.model = self.model.to("cuda").eval()
        mean = getattr(processor, "image_mean", [0.485, 0.456, 0.406])
        std = getattr(processor, "image_std", [0.229, 0.224, 0.225])
        self.mean = torch.tensor(mean, device="cuda", dtype=torch.float16).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device="cuda", dtype=torch.float16).view(1, 3, 1, 1)

        # Warmup CUDA kernels
        with torch.inference_mode():
            dummy = torch.zeros(1, 3, self.infer_h, self.infer_w, device="cuda", dtype=torch.float16)
            _ = self.model(pixel_values=dummy)
            torch.cuda.synchronize()
        print("Depth model ready on CUDA.")

        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def set_enabled(self, flag):
        self.enabled = flag
        if flag:
            self.frame_event.set()

    def set_infer_size(self, infer_size):
        self.infer_w, self.infer_h = infer_size
        self.frame_event.set()

    def submit_frame(self, small_bgr):
        if not self.enabled:
            return
        with self.in_lock:
            self.pending_bgr = small_bgr
        self.frame_event.set()

    def consume_latest(self):
        with self.out_lock:
            d = self.latest_depth
            self.latest_depth = None
            return d, self.latest_size

    def _run(self):
        ema_depth = None
        ema_min = None
        ema_max = None
        prev_small_rgb = None
        last_infer_t = 0.0

        while self.running:
            self.frame_event.wait(timeout=0.1)
            self.frame_event.clear()
            if not self.running or not self.enabled:
                continue

            if MAX_DEPTH_FPS > 0.0:
                dt = time.perf_counter() - last_infer_t
                min_dt = 1.0 / MAX_DEPTH_FPS
                if dt < min_dt:
                    time.sleep(min_dt - dt)

            with self.in_lock:
                bgr = self.pending_bgr
                self.pending_bgr = None

            if bgr is None:
                continue

            t0 = time.perf_counter()
            target_w, target_h = self.infer_w, self.infer_h

            with torch.inference_mode():
                # Upload ~1 MB slice -> GPU BGR->RGB -> anti-aliased resize -> FP16 normalize
                t_gpu = torch.from_numpy(bgr).to("cuda", non_blocking=True)
                t_rgb = t_gpu[:, :, [2, 1, 0]].permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
                t_resized = F.interpolate(
                    t_rgb, size=(target_h, target_w), mode="bilinear", align_corners=False, antialias=True
                )

                # Detect hard scene cuts (e.g., MPC video seek / tab switch)
                scene_cut = False
                if prev_small_rgb is None or prev_small_rgb.shape != t_resized.shape:
                    scene_cut = True
                else:
                    mad = (t_resized - prev_small_rgb).abs().mean().item()
                    if mad > 0.12:
                        scene_cut = True
                prev_small_rgb = t_resized

                x = (t_resized.half() - self.mean) / self.std
                pred = self.model(pixel_values=x).predicted_depth  # (1, H, W) inverse relative depth
                pred = pred.float().unsqueeze(1)

                # Subtle spatial smooth removes 14px patch grid artifacts without blurring depth edges
                pred = F.avg_pool2d(pred, kernel_size=3, stride=1, padding=1)

                # Robust percentile bounds + EMA so minor specular spots don't pulse the scene
                sample = pred.reshape(-1)[::4]
                q_low = torch.quantile(sample, 0.02).item()
                q_high = torch.quantile(sample, 0.98).item()

                if ema_min is None or scene_cut:
                    ema_min, ema_max = q_low, q_high
                else:
                    ema_min = 0.15 * q_low + 0.85 * ema_min
                    ema_max = 0.15 * q_high + 0.85 * ema_max

                span = max(ema_max - ema_min, 1e-4)
                d_norm = torch.clamp((pred - ema_min) / span, 0.0, 1.0)

                if ema_depth is None or scene_cut or ema_depth.shape != d_norm.shape:
                    ema_depth = d_norm
                else:
                    ema_depth = 0.65 * d_norm + 0.35 * ema_depth

                # Output ~232 KB FP16 numpy array (smooth 16-bit gradients, zero 8-bit banding)
                depth_np = ema_depth[0, 0].half().cpu().numpy()

            last_infer_t = time.perf_counter()
            dt_ms = (last_infer_t - t0) * 1000.0
            self.depth_fps = 1000.0 / max(dt_ms, 0.1)

            with self.out_lock:
                self.latest_depth = depth_np
                self.latest_size = (target_w, target_h)

    def stop(self):
        self.running = False
        self.frame_event.set()
        self.thread.join(timeout=1.5)
        torch.cuda.empty_cache()

# ==========================================
# 4. NON-BLOCKING DXGI CAPTURE THREAD
# ==========================================
class DesktopCapturer:
    def __init__(self, monitor_idx=0, depth_worker=None):
        self.monitor_idx = monitor_idx
        self.depth_worker = depth_worker
        self.lock = threading.Lock()
        self.latest_frame = None
        self.frame_size = None
        self.running = True
        self.ready_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        if USING_RAPIDSHOT:
            camera = dx_cap.create(output_idx=self.monitor_idx, output_color="BGRA", pool_output=False)
        else:
            camera = dx_cap.create(output_idx=self.monitor_idx, output_color="BGRA")

        try:
            while self.running:
                frame = camera.grab()
                if frame is not None:
                    h, w = frame.shape[:2]

                    # Feed a lightweight ~1 MB strided slice to the AI depth thread if enabled
                    if self.depth_worker is not None and self.depth_worker.enabled:
                        u0, v0, u1, v1 = self.depth_worker.crop_uv
                        x0, x1 = int(round(u0 * w)), int(round(u1 * w))
                        y0, y1 = int(round(v0 * h)), int(round(v1 * h))
                        crop_h = max(1, y1 - y0)
                        stride = max(1, crop_h // (self.depth_worker.infer_h * 2))
                        small_bgr = np.ascontiguousarray(frame[y0:y1:stride, x0:x1:stride, :3])
                        self.depth_worker.submit_frame(small_bgr)

                    with self.lock:
                        self.latest_frame = frame
                        self.frame_size = (w, h)
                    self.ready_event.set()
                else:
                    time.sleep(0.001)
        finally:
            try:
                camera.release()
            except Exception:
                pass

    def consume_latest(self):
        with self.lock:
            frame = self.latest_frame
            self.latest_frame = None
            return frame, self.frame_size

    def stop(self):
        self.running = False
        self.thread.join(timeout=1.0)

# ==========================================
# 5. VR & VIRTUAL SCREEN MATH HELPERS
# ==========================================
def get_openvr_matrices(vr_system, eye):
    e2h = vr_system.getEyeToHeadTransform(eye)
    eye_pos = (e2h[0][3], e2h[1][3], e2h[2][3])
    proj = vr_system.getProjectionMatrix(eye, 0.1, 100.0)
    proj_mat = np.array([[proj[i][j] for j in range(4)] for i in range(4)], dtype=np.float32)
    return np.linalg.inv(proj_mat).T.astype("f4").tobytes(), eye_pos

def get_mirror_inv_proj(fov_deg, aspect, near, far):
    f = 1.0 / np.tan(np.radians(fov_deg) / 2.0)
    proj = np.zeros((4, 4), dtype=np.float32)
    proj[0, 0] = f / aspect
    proj[1, 1] = f
    proj[2, 2] = (near + far) / (near - far)
    proj[2, 3] = (2.0 * near * far) / (near - far)
    proj[3, 2] = -1.0
    return np.linalg.inv(proj).T.astype("f4").tobytes()

def make_screen_inv_matrix(center_xyz, yaw_rad=0.0, pitch_rad=0.0):
    cy, sy = np.cos(yaw_rad), np.sin(yaw_rad)
    cp, sp = np.cos(pitch_rad), np.sin(pitch_rad)

    ry = np.array([
        [ cy, 0.0,  sy, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [-sy, 0.0,  cy, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float32)

    rx = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0,  cp, -sp, 0.0],
        [0.0,  sp,  cp, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float32)

    mat = ry @ rx
    mat[0, 3], mat[1, 3], mat[2, 3] = center_xyz
    inv_mat = np.linalg.inv(mat).astype(np.float32)
    return inv_mat, inv_mat.T.astype("f4").tobytes()

def get_hmd_anchor(hmd_mat_row_major):
    pos = hmd_mat_row_major[:3, 3].copy()
    fwd = -hmd_mat_row_major[:3, 2]
    fwd_xz = np.array([fwd[0], 0.0, fwd[2]], dtype=np.float32)
    norm = np.linalg.norm(fwd_xz)
    if norm < 1e-4:
        # Fallback if looking ~90 deg straight down/up (e.g. in floor mode)
        up = hmd_mat_row_major[:3, 1]
        sign = 1.0 if fwd[1] < 0.0 else -1.0
        up_xz = np.array([sign * up[0], 0.0, sign * up[2]], dtype=np.float32)
        up_norm = np.linalg.norm(up_xz)
        fwd_xz = np.array([0.0, 0.0, -1.0], dtype=np.float32) if up_norm < 1e-4 else (up_xz / up_norm)
    else:
        fwd_xz = fwd_xz / norm
    yaw = float(np.arctan2(-fwd_xz[0], -fwd_xz[2]))
    return pos, fwd_xz, yaw

# ==========================================
# 6. MAIN VR RENDER LOOP
# ==========================================
def main():
    enable_per_monitor_dpi()
    mon_left, mon_top, mon_w, mon_h = get_monitor_rect(MONITOR_INDEX)
    print(f"Monitor[{MONITOR_INDEX}]: {mon_w}x{mon_h} | Capture: {'rapidshot' if USING_RAPIDSHOT else 'dxcam'}")

    preset_idx = INITIAL_PRESET_IDX
    preset_name, preset_size = DEPTH_PRESETS[preset_idx]
    crop_uv = compute_center_crop_uv(mon_w, mon_h, CROP_ASPECT, CROP_HEIGHT_FRAC) if CROP_ENABLED else (0.0, 0.0, 1.0, 1.0)
    depth_worker = DepthWorker(DEPTH_MODEL_PATH, preset_size, crop_uv=crop_uv)

    try:
        vr_system = openvr.init(openvr.VRApplication_Scene)
        vr_compositor = openvr.VRCompositor()

        vr_overlay = openvr.VROverlay()
        last_dash_dismiss_t = 0.0
        auto_dismiss_until = time.perf_counter() + 10.0  # auto-close during first 10s of startup

    except openvr.OpenVRError as e:
        print(f"Failed to initialize SteamVR: {e}")
        depth_worker.stop()
        sys.exit(1)

    vr_width, vr_height = vr_system.getRecommendedRenderTargetSize()
    print(f"SteamVR Target Per Eye: {vr_width}x{vr_height}")

    pygame.init()
    mirror_w, mirror_h = MIRROR_SIZE
    pygame.display.set_mode((mirror_w, mirror_h), pygame.OPENGL | pygame.DOUBLEBUF)
    exclude_window_from_capture(pygame.display.get_wm_info()["window"])

    ctx = moderngl.create_context()

    left_fbo = ctx.framebuffer(color_attachments=[ctx.texture((vr_width, vr_height), 4)])
    right_fbo = ctx.framebuffer(color_attachments=[ctx.texture((vr_width, vr_height), 4)])

    openvr_left_tex = openvr.Texture_t()
    openvr_left_tex.handle = int(left_fbo.color_attachments[0].glo)
    openvr_left_tex.eType = openvr.TextureType_OpenGL
    openvr_left_tex.eColorSpace = openvr.ColorSpace_Gamma

    openvr_right_tex = openvr.Texture_t()
    openvr_right_tex.handle = int(right_fbo.color_attachments[0].glo)
    openvr_right_tex.eType = openvr.TextureType_OpenGL
    openvr_right_tex.eColorSpace = openvr.ColorSpace_Gamma

    left_inv_proj, left_eye_pos = get_openvr_matrices(vr_system, openvr.Eye_Left)
    right_inv_proj, right_eye_pos = get_openvr_matrices(vr_system, openvr.Eye_Right)
    mirror_inv_proj = get_mirror_inv_proj(65.0, mirror_w / mirror_h, 0.1, 100.0)

    capturer = DesktopCapturer(MONITOR_INDEX, depth_worker=depth_worker)
    capturer.ready_event.wait(timeout=2.0)

    tex_w, tex_h = mon_w, mon_h
    screen_tex = ctx.texture((tex_w, tex_h), 4)
    screen_tex.swizzle = "BGRA"
    screen_tex.repeat_x = False
    screen_tex.repeat_y = False
    screen_tex.anisotropy = 8.0
    screen_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)

    # Half-float depth texture (neutral 0.5 until first inference finishes)
    depth_w, depth_h = preset_size
    depth_tex = ctx.texture((depth_w, depth_h), 1, dtype="f2")
    depth_tex.repeat_x = False
    depth_tex.repeat_y = False
    depth_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    depth_tex.write(np.full((depth_h, depth_w), 0.5, dtype=np.float16))

    # --- 6-DOF + 2.5D HEIGHTFIELD RAYMARCH SHADER ---
    prog = ctx.program(
        vertex_shader="""
            #version 330
            in vec2 in_vert;
            void main() { gl_Position = vec4(in_vert, 0.0, 1.0); }
        """,
        fragment_shader="""
            #version 330
            uniform vec2 u_resolution;
            uniform mat4 u_inv_proj;
            uniform vec3 u_eye_pos;
            uniform mat4 u_hmd_pose;

            uniform mat4 u_inv_screen_pose;
            uniform vec2 u_screen_half_size;
            uniform vec2 u_screen_res;
            uniform vec2 u_cursor_uv;
            uniform float u_cursor_visible;

            uniform float u_depth_enabled;
            uniform float u_depth_strength;

            uniform sampler2D tex_screen;
            uniform sampler2D tex_depth;

            out vec4 f_color;

            uniform vec4 u_depth_crop_uv; // (u_min, v_min, u_max, v_max)
            uniform vec2 u_faux_parallax; // soft-clamped HMD lean/turn parallax boost
            uniform float u_z_scale;

            float sample_bezel_depth(vec2 p_uv) {
                vec2 d_uv = (p_uv - u_depth_crop_uv.xy) / (u_depth_crop_uv.zw - u_depth_crop_uv.xy);
                if (d_uv.x <= 0.0 || d_uv.x >= 1.0 || d_uv.y <= 0.0 || d_uv.y >= 1.0) {
                    return 0.0;
                }
                float edge = smoothstep(0.0, 0.02, d_uv.x)
                           * smoothstep(0.0, 0.02, 1.0 - d_uv.x)
                           * smoothstep(0.0, 0.02, d_uv.y)
                           * smoothstep(0.0, 0.02, 1.0 - d_uv.y);
                float d = texture(tex_depth, d_uv).r - 0.5;
                return d * edge * u_depth_strength;
            }

            void main() {
                vec2 ndc = (gl_FragCoord.xy / u_resolution) * 2.0 - 1.0;
                vec4 target = u_inv_proj * vec4(ndc, -1.0, 1.0);
                vec3 local_rd = normalize(target.xyz / target.w);

                vec3 world_ro = (u_hmd_pose * vec4(u_eye_pos, 1.0)).xyz;
                vec3 world_rd = normalize((u_hmd_pose * vec4(local_rd, 0.0)).xyz);

                vec3 scr_ro = (u_inv_screen_pose * vec4(world_ro, 1.0)).xyz;
                vec3 scr_rd = normalize((u_inv_screen_pose * vec4(world_rd, 0.0)).xyz);

                vec3 color = vec3(0.02, 0.02, 0.025);

                if (scr_rd.z < -1e-5) {
                    float t = -scr_ro.z / scr_rd.z;
                    if (t > 0.0) {
                        vec3 hit = scr_ro + scr_rd * t;
                        if (abs(hit.x) <= u_screen_half_size.x && abs(hit.y) <= u_screen_half_size.y) {
                            vec2 uv = vec2(
                                (hit.x / u_screen_half_size.x) * 0.5 + 0.5,
                                0.5 - (hit.y / u_screen_half_size.y) * 0.5
                            );

                            vec2 uv_slope = vec2(
                                (scr_rd.x / scr_rd.z) / (2.0 * u_screen_half_size.x),
                               -(scr_rd.y / scr_rd.z) / (2.0 * u_screen_half_size.y)
                            );

                            vec2 faux_slope = vec2(
                                 u_faux_parallax.x / (2.0 * u_screen_half_size.x),
                                -u_faux_parallax.y / (2.0 * u_screen_half_size.y)
                            );

                            vec2 ray_slope = uv_slope * u_z_scale + faux_slope;

                            vec2 final_uv = uv;
                            if (u_depth_enabled > 0.5 && u_depth_strength > 0.001) {
                                //const int STEPS = 8;
                                const int STEPS = 24;
                                //const int STEPS = 32;

                                float z_top =  0.5 * u_depth_strength;
                                float z_bot = -0.5 * u_depth_strength;
                                float dz = (z_top - z_bot) / float(STEPS);

                                float prev_diff = -1.0;

                                vec2 d_uv_center = (uv - u_depth_crop_uv.xy) / (u_depth_crop_uv.zw - u_depth_crop_uv.xy);
                                bool near_crop = (d_uv_center.x > -0.05 && d_uv_center.x < 1.05 &&
                                                  d_uv_center.y > -0.05 && d_uv_center.y < 1.05);

                                if (near_crop) {
                                    for (int i = 0; i <= STEPS; i++) {
                                        float z = z_top - float(i) * dz;
                                        vec2 test_uv = clamp(uv + ray_slope * z, 0.001, 0.999);
                                        float surface_z = sample_bezel_depth(test_uv);
                                        float diff = z - surface_z;
                                        if (diff <= 0.0) {
                                            float w = (prev_diff > 0.0) ? (prev_diff / (prev_diff - diff)) : 1.0;
                                            float hit_z = (z + dz) - w * dz;
                                            final_uv = clamp(uv + ray_slope * hit_z, 0.001, 0.999);
                                            break;
                                        }
                                        prev_diff = diff;
                                    }
                                }
                            }

                            color = texture(tex_screen, final_uv).rgb;

                            // Cursor floats on the exact 3D depth plane of the hovered pixel
                            if (u_cursor_visible > 0.5) {
                                float cursor_z = (u_depth_enabled > 0.5) ? sample_bezel_depth(u_cursor_uv) : 0.0;
                                vec2 cursor_plane_uv = uv + ray_slope * cursor_z;
                                vec2 d = (cursor_plane_uv - u_cursor_uv) * u_screen_res;
                                if (d.x >= -2.0 && d.x <= 16.0 && d.y >= -2.0 && d.y <= 21.0) {
                                    bool in_fill = (d.x >= 0.0 && d.y >= d.x && d.y <= (18.0 - 0.3846 * d.x));
                                    bool in_edge = (d.x >= -1.5 && d.x <= 14.5 && d.y >= (d.x - 2.0) && d.y <= (19.5 - 0.3846 * d.x));
                                    if (in_fill) color = vec3(1.0);
                                    else if (in_edge) color = vec3(0.0);
                                }
                            }
                        }
                    }
                }

                f_color = vec4(color, 1.0);
            }
        """,
    )

    vbo = ctx.buffer(np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype="f4").tobytes())
    vao = ctx.vertex_array(prog, [(vbo, "2f", "in_vert")])

    pad = XboxController()

    screen_dist = SCREEN_DISTANCE_M
    screen_width = SCREEN_WIDTH_M
    screen_height_offset = 0.0
    screen_side_offset = 0.0
    screen_pitch = 0.0          # 0.0 = vertical wall, -np.pi/2 = flat floor

    screen_anchor = np.array([0.0, SCREEN_HEIGHT_OFFSET_M, 0.0], dtype=np.float32)
    screen_fwd_xz = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    screen_yaw = 0.0

    holo_enabled = False
    holo_blend = 0.0
    holo_time = 0.0

    last_hmd_mat = np.eye(4, dtype=np.float32)
    hmd_pose_bytes = last_hmd_mat.T.tobytes()
    has_valid_hmd = False
    neutral_hmd_pos = None

    depth_enabled = INITIAL_DEPTH_ENABLED
    depth_strength = INITIAL_DEPTH_STRENGTH

    show_mirror = True
    show_cursor = True

    poses = []
    running = True
    last_title_t = 0.0
    prev_loop_t = time.perf_counter()

    while running:
        now = time.perf_counter()
        dt = min(now - prev_loop_t, 0.05)  # cap dt so hitches don't jump values
        prev_loop_t = now

        # --- KEYBOARD ---
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_F1:
                    if has_valid_hmd:
                        screen_anchor, screen_fwd_xz, screen_yaw = get_hmd_anchor(last_hmd_mat)
                        neutral_hmd_pos = last_hmd_mat[:3, 3].copy()
                elif event.key == pygame.K_d:
                    depth_enabled = not depth_enabled
                    depth_worker.set_enabled(depth_enabled)
                elif event.key == pygame.K_h:
                    holo_enabled = not holo_enabled
                elif event.key == pygame.K_q:
                    preset_idx = (preset_idx + 1) % len(DEPTH_PRESETS)
                    preset_name, preset_size = DEPTH_PRESETS[preset_idx]
                    depth_worker.set_infer_size(preset_size)
                elif event.key == pygame.K_LEFTBRACKET:
                    depth_strength = max(0.0, depth_strength - 0.01)
                elif event.key == pygame.K_RIGHTBRACKET:
                    depth_strength = min(MAX_DEPTH_STRENGTH, depth_strength + 0.01)
                elif event.key == pygame.K_m:
                    show_mirror = not show_mirror
                elif event.key == pygame.K_c:
                    show_cursor = not show_cursor
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_UP):
                    screen_width = min(6.0, screen_width + 0.2)
                elif event.key in (pygame.K_MINUS, pygame.K_DOWN):
                    screen_width = max(1.0, screen_width - 0.2)

        # --- XBOX CONTROLLER (dt-scaled, works without window focus) ---
        pad.update()
        if pad.connected:
            if pad.pressed("A"):
                if has_valid_hmd:
                    screen_anchor, screen_fwd_xz, screen_yaw = get_hmd_anchor(last_hmd_mat)
                    neutral_hmd_pos = last_hmd_mat[:3, 3].copy()

            if pad.pressed("B"):
                holo_enabled = not holo_enabled

            if pad.pressed("START"):
                screen_dist = SCREEN_DISTANCE_M
                screen_height_offset = 0.0
                screen_side_offset = 0.0
                screen_pitch = 0.0
                holo_enabled = False
                if has_valid_hmd:
                    screen_anchor, screen_fwd_xz, screen_yaw = get_hmd_anchor(last_hmd_mat)
                    neutral_hmd_pos = last_hmd_mat[:3, 3].copy()
                else:
                    screen_anchor = np.array([0.0, SCREEN_HEIGHT_OFFSET_M, 0.0], dtype=np.float32)
                    screen_fwd_xz = np.array([0.0, 0.0, -1.0], dtype=np.float32)
                    screen_yaw = 0.0

            if pad.pressed("X"):
                if screen_pitch > -np.pi * 0.25:
                    screen_pitch = -np.pi * 0.5
                    screen_height_offset = -1.0   # drop to waist/floor level so you look down onto it
                else:
                    screen_pitch = 0.0
                    screen_height_offset = 0.0

            if pad.pressed("Y"):
                preset_idx = (preset_idx + 1) % len(DEPTH_PRESETS)
                preset_name, preset_size = DEPTH_PRESETS[preset_idx]
                depth_worker.set_infer_size(preset_size)

            # Smooth analog adjustments
            if pad.ry != 0.0:
                screen_pitch = float(np.clip(screen_pitch + pad.ry * 1.4 * dt, -np.pi * 0.5, 0.45))
            if pad.ly != 0.0:
                screen_height_offset = float(np.clip(screen_height_offset + pad.ly * 1.2 * dt, -2.0, 2.0))
            if pad.lx != 0.0:
                screen_side_offset = float(np.clip(screen_side_offset + pad.lx * 1.2 * dt, -2.5, 2.5))
            if pad.lt != 0.0 or pad.rt != 0.0:
                screen_dist = float(np.clip(screen_dist + (pad.rt - pad.lt) * 1.5 * dt, 0.6, 8.0))
            if pad.held("LB"):
                screen_width = max(1.0, screen_width - 1.5 * dt)
            if pad.held("RB"):
                screen_width = min(6.0, screen_width + 1.5 * dt)
            if pad.held("DPAD_LEFT"):
                depth_strength = max(0.0, depth_strength - 0.15 * dt)
            if pad.held("DPAD_RIGHT"):
                depth_strength = min(MAX_DEPTH_STRENGTH, depth_strength + 0.15 * dt)

        # Base screen pose (used as stable reference for head tracking)
        screen_right_xz = np.array([np.cos(screen_yaw), 0.0, -np.sin(screen_yaw)], dtype=np.float32)
        center_xyz = (
            screen_anchor
            + screen_fwd_xz * screen_dist
            + screen_right_xz * screen_side_offset
            + np.array([0.0, screen_height_offset, 0.0], dtype=np.float32)
        )

        # --- HOLOGRAM / ALIVENESS MOTION (smooth ease-in/out + synced faux parallax) ---
        target_blend = 1.0 if holo_enabled else 0.0
        if holo_blend < target_blend:
            holo_blend = min(1.0, holo_blend + dt / 0.6)
        elif holo_blend > target_blend:
            holo_blend = max(0.0, holo_blend - dt / 0.6)

        if holo_blend > 0.0:
            holo_time += dt * holo_blend
            b = holo_blend * holo_blend * (3.0 - 2.0 * holo_blend)
            s_yaw = float(np.sin(HOLO_SPEED * holo_time))
            s_pitch = float(np.sin(HOLO_SPEED * 1.37 * holo_time))

            holo_yaw = b * float(np.radians(HOLO_YAW_DEG)) * s_yaw
            holo_pitch = b * float(np.radians(HOLO_PITCH_DEG)) * s_pitch
            holo_offset = (
                screen_right_xz * (b * HOLO_SWAY_M * s_yaw)
                + np.array([0.0, -b * HOLO_BOB_M * s_pitch, 0.0], dtype=np.float32)
            )
            holo_faux_x = -b * HOLO_PARALLAX * s_yaw
            holo_faux_y =  b * HOLO_PARALLAX * s_pitch
        else:
            holo_time = 0.0
            holo_yaw = 0.0
            holo_pitch = 0.0
            holo_offset = np.zeros(3, dtype=np.float32)
            holo_faux_x = 0.0
            holo_faux_y = 0.0

        eff_center_xyz = center_xyz + holo_offset
        inv_screen_mat, inv_screen_bytes = make_screen_inv_matrix(
            eff_center_xyz, screen_yaw + holo_yaw, screen_pitch + holo_pitch
        )

        # Update window title twice per second with live Depth AI FPS & controller/tilt state
        if now - last_title_t > 0.5:
            status = f"ON {preset_name} @ {depth_worker.depth_fps:.1f} FPS" if depth_enabled else "OFF (2D)"
            pygame.display.set_caption(
                f"VR Desktop Phase 2 | [D] 3D: {status} | Strength: {depth_strength:.2f}m | "
                f"Pitch: {np.degrees(screen_pitch):.0f}deg | [H/B] Holo: {'ON' if holo_enabled else 'OFF'} | "
                f"Pad: {'ON' if pad.connected else 'OFF'} | [F1/A] Recenter"
            )
            last_title_t = now

        # Dismiss SteamVR dashboard automatically during startup
        if now < auto_dismiss_until and (now - last_dash_dismiss_t) > 1.5:
            try:
                if vr_overlay.isDashboardVisible():
                    os.startfile("vrmonitor://debugcommands/system_dashboard_toggle")
                    last_dash_dismiss_t = now
            except Exception:
                pass

        # 1. Upload desktop frame ONLY when DXGI detects changed pixels
        frame, frame_size = capturer.consume_latest()
        if frame is not None:
            if frame_size != (tex_w, tex_h):
                tex_w, tex_h = frame_size
                screen_tex.release()
                screen_tex = ctx.texture((tex_w, tex_h), 4)
                screen_tex.swizzle = "BGRA"
                screen_tex.repeat_x = False
                screen_tex.repeat_y = False
                screen_tex.anisotropy = 8.0
            screen_tex.write(np.ascontiguousarray(frame))
            screen_tex.build_mipmaps()
            screen_tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)

        # 2. Upload depth map ONLY when DepthWorker finishes a new inference
        if depth_enabled:
            d_map, (dw, dh) = depth_worker.consume_latest()
            if d_map is not None:
                if (dw, dh) != (depth_w, depth_h):
                    depth_w, depth_h = dw, dh
                    depth_tex.release()
                    depth_tex = ctx.texture((depth_w, depth_h), 1, dtype="f2")
                    depth_tex.repeat_x = False
                    depth_tex.repeat_y = False
                    depth_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                depth_tex.write(np.ascontiguousarray(d_map))

        aspect = tex_w / float(tex_h)
        half_w = screen_width * 0.5
        half_h = (screen_width / aspect) * 0.5

        cursor_uv, cursor_vis = get_cursor_uv(mon_left, mon_top, tex_w, tex_h)
        if not show_cursor:
            cursor_vis = 0.0

        screen_tex.use(location=0)
        prog["tex_screen"].value = 0
        depth_tex.use(location=1)
        prog["tex_depth"].value = 1

        # --- UNIFIED FAUX PARALLAX (compatible with any pitch / height / side / distance) ---
        hmd_pos = last_hmd_mat[:3, 3]
        hmd_fwd = -last_hmd_mat[:3, 2]

        if has_valid_hmd and neutral_hmd_pos is None:
            neutral_hmd_pos = hmd_pos.copy()

        if neutral_hmd_pos is not None:
            # Orthonormal view basis from neutral eye position -> base screen center.
            # Keeps head-tracking reference steady even while Hologram mode floats/tilts.
            to_scr = center_xyz - neutral_hmd_pos
            to_scr_len = float(np.linalg.norm(to_scr))
            ref_dir = (to_scr / to_scr_len) if to_scr_len > 1e-4 else -inv_screen_mat[2, :3]

            ref_up = np.cross(screen_right_xz, ref_dir)
            ref_up_len = float(np.linalg.norm(ref_up))
            ref_up = (ref_up / ref_up_len) if ref_up_len > 1e-4 else inv_screen_mat[1, :3]
            ref_right = np.cross(ref_dir, ref_up)

            head_delta = hmd_pos - neutral_hmd_pos
            dx = float(np.dot(head_delta, ref_right))
            dy = float(np.dot(head_delta, ref_up))
            dz = float(np.dot(head_delta, ref_dir))  # + = leaned toward screen

            fwd_x = float(np.dot(hmd_fwd, ref_right))
            fwd_y = float(np.dot(hmd_fwd, ref_up))
        else:
            dx = dy = dz = 0.0
            fwd_x = fwd_y = 0.0

        # Guardrail 1: Smoothly saturate head translation (peaks smoothly around +/-0.25m lean)
        lean_x = float(np.tanh(dx / 0.25)) * HEAD_LEAN_PARALLAX
        lean_y = float(np.tanh(dy / 0.25)) * HEAD_LEAN_PARALLAX

        # Guardrail 2: Smoothly saturate head turn/tilt (gentle peek effect; caps around ~18 deg)
        turn_x = float(np.tanh(fwd_x / 0.30)) * HEAD_TURN_PARALLAX
        turn_y = float(np.tanh(fwd_y / 0.30)) * HEAD_TURN_PARALLAX

        # Positive = leaned forward toward screen, Negative = leaned back
        z_norm = float(np.tanh(dz / 0.25))  # Smoothly saturates around +/-25 cm lean

        if z_norm >= 0.0:
            z_scale = 1.0 + z_norm * HEAD_Z_FORWARD_BOOST
            depth_strength_eff = depth_strength * (1.0 + z_norm * HEAD_Z_RELIEF_BOOST)
        else:
            z_scale = 1.0 + z_norm * HEAD_Z_BACK_REDUCE
            depth_strength_eff = depth_strength * (1.0 + z_norm * (HEAD_Z_RELIEF_BOOST * 0.6))

        prog["u_depth_strength"].value = depth_strength_eff
        prog["u_faux_parallax"].value = (lean_x + turn_x + holo_faux_x, lean_y + turn_y + holo_faux_y)
        prog["u_z_scale"].value = z_scale
        # ---------------------

        prog["u_hmd_pose"].write(hmd_pose_bytes)
        prog["u_inv_screen_pose"].write(inv_screen_bytes)
        prog["u_screen_half_size"].value = (half_w, half_h)
        prog["u_screen_res"].value = (float(tex_w), float(tex_h))
        prog["u_cursor_uv"].value = cursor_uv
        prog["u_cursor_visible"].value = cursor_vis
        prog["u_depth_enabled"].value = 1.0 if depth_enabled else 0.0
        prog["u_depth_crop_uv"].value = crop_uv  # (0.0, 0.0, 1.0, 1.0) if crop disabled

        # --- PASS 1: LEFT EYE ---
        left_fbo.use()
        prog["u_resolution"].value = (vr_width, vr_height)
        prog["u_inv_proj"].write(left_inv_proj)
        prog["u_eye_pos"].value = left_eye_pos
        vao.render(moderngl.TRIANGLE_STRIP)

        # --- PASS 2: RIGHT EYE ---
        right_fbo.use()
        prog["u_resolution"].value = (vr_width, vr_height)
        prog["u_inv_proj"].write(right_inv_proj)
        prog["u_eye_pos"].value = right_eye_pos
        vao.render(moderngl.TRIANGLE_STRIP)

        try:
            vr_compositor.submit(openvr.Eye_Left, openvr_left_tex)
            vr_compositor.submit(openvr.Eye_Right, openvr_right_tex)
        except openvr.error_code.CompositorError_DoNotHaveFocus:
            pass

        # --- PASS 3: DESKTOP MIRROR ---
        if show_mirror:
            ctx.screen.use()
            prog["u_resolution"].value = (mirror_w, mirror_h)
            prog["u_inv_proj"].write(mirror_inv_proj)
            prog["u_eye_pos"].value = (0.0, 0.0, 0.0)
            vao.render(moderngl.TRIANGLE_STRIP)
            pygame.display.flip()

        # --- ACQUIRE 6-DOF TRACKING FOR NEXT FRAME ---
        poses, _ = vr_compositor.waitGetPoses(poses, None)
        hmd_pose = poses[openvr.k_unTrackedDeviceIndex_Hmd]
        if hmd_pose.bPoseIsValid:
            m = hmd_pose.mDeviceToAbsoluteTracking
            last_hmd_mat = np.eye(4, dtype=np.float32)
            for r in range(3):
                for c in range(4):
                    last_hmd_mat[r, c] = m[r][c]
            hmd_pose_bytes = last_hmd_mat.T.tobytes()
            has_valid_hmd = True

    capturer.stop()
    depth_worker.stop()
    openvr.shutdown()
    pygame.quit()


if __name__ == "__main__":
    main()
