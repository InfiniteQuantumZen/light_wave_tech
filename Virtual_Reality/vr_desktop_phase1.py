"""
R&D: Here is a complete reimagining of 2.5D_vr_main.py tailored to your two-phase
plan, your 3440×1440 desktop, and your PSVR2 (~4000×4000 per eye at 190% SteamVR
supersampling).

Architectural Decisions: Why This Structure Works Best for Phase 1 → Phase 2

1.  DirectX Capture (rapidshot / dxcam) + OpenGL Stereo Renderer (moderngl) for
    Phase 1

      - As noted in research.txt, Python has no pip-installable "ModernGL for
        DirectX 11" equivalent (DirectPython 11 is obsolete, and wgpu-py targets
        Vulkan/DX12 rather than D3D11). Writing a pure Direct3D 11 renderer in
        Python requires ~500 lines of raw ctypes COM vtable pointers for
        ID3D11Device, swapchains, HLSL compilation, and render targets.
      - Instead, for Phase 1, we shift screen acquisition to DirectX (DXGI
        Desktop Duplication) via rapidshot (preferred because its GpuConverter
        gives you zero-copy PyTorch/TensorRT tensors in Phase 2) with dxcam as
        an automatic fallback.
      - Zero CPU color conversion: Both rapidshot and dxcam output raw BGRA. By
        setting screen_tex.swizzle = 'BGRA' in moderngl, OpenGL swaps the
        channels for free on the GPU.
      - Idle-frame efficiency: DXGI Desktop Duplication only emits a frame when
        pixels on the screen actually change (grab() returns None when idle). A
        background capture thread grabs changed frames asynchronously, so your
        90Hz/120Hz PSVR2 head tracking (waitGetPoses) never blocks on
        AcquireNextFrame.
      - Future zero-copy upgrade: Once Phase 1 + Phase 2 depth stereo are
        proven, if uploading 3440×1440 (19.8 MB) on active video frames ever
        cuts into your frame budget, you can bridge the ID3D11Texture2D directly
        into moderngl via WGL_NV_DX_interop2 or port the ~150 lines of renderer
        code to D3D11 (openvr.TextureType_DirectX) without changing any of your
        VR math or depth logic.

2.  Four Desktop-in-VR Pitfalls Solved in Phase 1

      - Invisible Mouse Cursor: DXGI Desktop Duplication omits the hardware
        mouse cursor from the desktop surface texture. The script queries Win32
        GetCursorInfo (with Per-Monitor DPI Awareness enabled so 3440×1440
        coordinates match 1:1 even if Windows scaling is >100%) and draws a
        crisp, anti-aliased arrow cursor inside the VR shader at full ~4000×4000
        clarity.
      - No "Hall of Mirrors" Self-Capture: Calling
        SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE) (0x00000011) on
        the desktop mirror window makes Windows DWM exclude the VR mirror window
        from DXGI capture—so it won't obstruct your desktop or create infinite
        recursion inside VR.
      - Sharp Desktop Text at ~4000×4000: Calling build_mipmaps() + anisotropy
        = 8.0 on the 3440×1440 texture prevents small Windows/browser text from
        shimmering as you move your head.
      - Ultrawide Geometry + Recentering: Replaces the two portrait slots with a
        single 3440×1440 (2.389:1) virtual plane, plus an R hotkey to snap the
        screen directly in front of wherever you are sitting with your PSVR2.

How Phase 2 (Real-Time Depth Map Stereo) Plugs Directly Into This

Once you confirm Phase 1 feels crisp, responsive, and comfortable on your PSVR2,
here is the cleanest way to add Depth Anything stereo in Phase 2:

1.  Model Choice for 3440×1440 Real-Time Stereo:

      - Depth Anything V2 Small (ViT-S, ~25M params) exported to TensorRT FP16
        (or ONNX Runtime CUDA EP) at 518×224 (matching your 21:9 aspect ratio as
        a multiple of patch size 14).
      - At 518×224 FP16 on an RTX GPU, inference takes ~2–5 ms, and running it
        asynchronously in a GPU worker thread decouples AI inference rate
        (e.g., 60–90 Hz) from your 90Hz/120Hz PSVR2 compositor loop.
      - For movies/YouTube/VLC, adding a lightweight temporal EMA smoothing
        (depth = 0.8 * curr + 0.2 * prev) prevents depth flicker between frames
        without hurting responsiveness.

2.  Zero-Copy Capture → AI Pipeline via rapidshot:

      - Instead of resizing 3440×1440 on the CPU, rapidshot's GpuConverter
        downscales and normalizes the DXGI texture straight on the GPU into a
        (1, 3, 224, 518) FP16 PyTorch tensor (to_torch()), runs Depth Anything
        V2, and only transfers the tiny 518×224 (~116 KB FP16/uint8) depth map
        into a second texture tex_depth (location 1).

3.  Replacing the Old Brightness Hack in the Fragment Shader:

      - In your original script, depth was approximated from pixel luminance
        (brightness = dot(base_color.rgb, ...)).
      - In Phase 2, you pass tex_depth into the fragment shader and do a
        short 6–8 step ray-heightfield march (or inverse parallax shift along
        the view ray (scr_rd.xy / abs(scr_rd.z)) weighted by u_depth_strength),
        clamping around steep depth discontinuities so foreground objects pop
        out in true 3D without halo artifacts—and keeping the cursor rendered on
        top (or matched to the hovered surface's depth!) so clicking Windows
        icons remains effortless.

4.  Optional Pure-D3D11 / Interop Optimization:

      - Because PSVR2 at 190% (~4000×4000 per eye) already pushes ~32M
        pixels/frame, if you notice any frame drops during 60fps video playback
        in Phase 1 or Phase 2, toggle M off first (disables the mirror pass),
        and if needed we can either add WGL_NV_DX_interop2 (ctypes binding the
        DXGI ID3D11Texture2D straight into screen_tex.glo with zero CPU copy) or
        migrate the renderer to Direct3D 11 (TextureType_DirectX).
"""

# pip install rapidshot moderngl pygame openvr numpy
# (or `pip install dxcam` instead of rapidshot)

import ctypes
import ctypes.wintypes
import threading
import time
import sys
import numpy as np
import pygame
import moderngl
import openvr
import openvr.error_code

# Prefer rapidshot (sets up zero-copy GPU tensors for Phase 2); fallback to dxcam
try:
    import rapidshot as dx_cap
    USING_RAPIDSHOT = True
except ImportError:
    import dxcam as dx_cap
    USING_RAPIDSHOT = False

# ==========================================
# 1. CONFIGURATION
# ==========================================
MONITOR_INDEX = 0               # 0 = primary monitor (3440x1440)
SCREEN_DISTANCE_M = 2.0         # Virtual screen distance in meters
SCREEN_WIDTH_M = 3.10           # Virtual width in meters (height auto-matches 3440:1440 -> ~1.30m)
SCREEN_HEIGHT_OFFSET_M = 1.45   # Initial height off the floor (meters)
MIRROR_SIZE = (960, 402)        # 21:9 mirror window (excluded from DXGI capture)

# ==========================================
# 2. WIN32 HELPERS (DPI, CURSOR, CAPTURE EXCLUSION)
# ==========================================
user32 = ctypes.windll.user32
WDA_EXCLUDEFROMCAPTURE = 0x00000011
CURSOR_SHOWING = 0x00000001


def enable_per_monitor_dpi():
    """Ensure GetCursorInfo & monitor rects return native physical pixels (3440x1440)."""
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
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
    # Put primary monitor first to align with output_idx=0 convention
    monitors.sort(key=lambda m: (m[4] & 1) == 0)
    if 0 <= index < len(monitors):
        left, top, w, h, _ = monitors[index]
        return left, top, w, h
    w = user32.GetSystemMetrics(0)
    h = user32.GetSystemMetrics(1)
    return 0, 0, w, h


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
    """Hide the pygame mirror window from DXGI Desktop Duplication (Win10 2004+ / Win11)."""
    try:
        ok = user32.SetWindowDisplayAffinity(ctypes.wintypes.HWND(hwnd), WDA_EXCLUDEFROMCAPTURE)
        if not ok:
            print("Warning: WDA_EXCLUDEFROMCAPTURE failed (minimize mirror window to avoid recursion).")
    except Exception as e:
        print(f"Warning: Could not set display affinity: {e}")


# ==========================================
# 3. NON-BLOCKING DXGI CAPTURE THREAD
# ==========================================
class DesktopCapturer:
    def __init__(self, monitor_idx=0):
        self.monitor_idx = monitor_idx
        self.lock = threading.Lock()
        self.latest_frame = None
        self.frame_size = None
        self.running = True
        self.ready_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        # Create DXGI camera inside the capture thread so COM/DXGI ownership stays clean
        if USING_RAPIDSHOT:
            camera = dx_cap.create(output_idx=self.monitor_idx, output_color="BGRA", pool_output=False)
        else:
            camera = dx_cap.create(output_idx=self.monitor_idx, output_color="BGRA")

        try:
            while self.running:
                frame = camera.grab()
                if frame is not None:
                    h, w = frame.shape[:2]
                    with self.lock:
                        self.latest_frame = frame
                        self.frame_size = (w, h)
                    self.ready_event.set()
                else:
                    # Desktop is idle (0 pixel changes); avoid burning CPU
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
# 4. VR & VIRTUAL SCREEN MATH HELPERS
# ==========================================
def get_openvr_matrices(vr_system, eye):
    e2h = vr_system.getEyeToHeadTransform(eye)
    eye_pos = (e2h[0][3], e2h[1][3], e2h[2][3])

    proj = vr_system.getProjectionMatrix(eye, 0.1, 100.0)
    proj_mat = np.array([[proj[i][j] for j in range(4)] for i in range(4)], dtype=np.float32)
    inv_proj = np.linalg.inv(proj_mat)
    return inv_proj.T.astype("f4").tobytes(), eye_pos


def get_mirror_inv_proj(fov_deg, aspect, near, far):
    f = 1.0 / np.tan(np.radians(fov_deg) / 2.0)
    proj = np.zeros((4, 4), dtype=np.float32)
    proj[0, 0] = f / aspect
    proj[1, 1] = f
    proj[2, 2] = (near + far) / (near - far)
    proj[2, 3] = (2.0 * near * far) / (near - far)
    proj[3, 2] = -1.0
    return np.linalg.inv(proj).T.astype("f4").tobytes()


def make_screen_inv_matrix(center_xyz, yaw_rad=0.0):
    """Build inverse of the virtual screen's world transform (upright, facing viewer)."""
    c, s = np.cos(yaw_rad), np.sin(yaw_rad)
    mat = np.eye(4, dtype=np.float32)
    mat[0, 0], mat[0, 2] = c, s
    mat[2, 0], mat[2, 2] = -s, c
    mat[0, 3], mat[1, 3], mat[2, 3] = center_xyz
    return np.linalg.inv(mat).T.astype("f4").tobytes()


def recenter_screen_to_hmd(hmd_mat_row_major, distance):
    pos = hmd_mat_row_major[:3, 3]
    fwd = -hmd_mat_row_major[:3, 2]
    fwd_xz = np.array([fwd[0], 0.0, fwd[2]], dtype=np.float32)
    norm = np.linalg.norm(fwd_xz)
    if norm < 1e-4:
        fwd_xz = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    else:
        fwd_xz /= norm
    yaw = float(np.arctan2(-fwd_xz[0], -fwd_xz[2]))
    center = pos + fwd_xz * distance
    return make_screen_inv_matrix(center, yaw)


# ==========================================
# 5. MAIN VR RENDER LOOP
# ==========================================
def main():
    enable_per_monitor_dpi()
    mon_left, mon_top, mon_w, mon_h = get_monitor_rect(MONITOR_INDEX)
    print(f"Captured Monitor[{MONITOR_INDEX}]: {mon_w}x{mon_h} at ({mon_left}, {mon_top}) | Backend: {'rapidshot' if USING_RAPIDSHOT else 'dxcam'}")

    try:
        vr_system = openvr.init(openvr.VRApplication_Scene)
        vr_compositor = openvr.VRCompositor()
    except openvr.OpenVRError as e:
        print(f"Failed to initialize SteamVR: {e}")
        sys.exit(1)

    vr_width, vr_height = vr_system.getRecommendedRenderTargetSize()
    print(f"SteamVR Render Target Per Eye: {vr_width}x{vr_height}")

    pygame.init()
    mirror_w, mirror_h = MIRROR_SIZE
    pygame.display.set_caption("VR Desktop Mirror (Excluded from Capture) | [R] Recenter  [M] Mirror  [C] Cursor")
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

    # Start DXGI Desktop Duplication
    capturer = DesktopCapturer(MONITOR_INDEX)
    capturer.ready_event.wait(timeout=2.0)

    tex_w, tex_h = mon_w, mon_h
    screen_tex = ctx.texture((tex_w, tex_h), 4)
    screen_tex.swizzle = "BGRA"
    screen_tex.repeat_x = False
    screen_tex.repeat_y = False
    screen_tex.anisotropy = 8.0
    screen_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)

    # --- 6-DOF VIRTUAL MONITOR SHADER ---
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

            uniform sampler2D tex_screen;
            // Phase 2 hook: uniform sampler2D tex_depth; uniform float u_depth_strength;

            out vec4 f_color;

            void main() {
                vec2 ndc = (gl_FragCoord.xy / u_resolution) * 2.0 - 1.0;
                vec4 target = u_inv_proj * vec4(ndc, -1.0, 1.0);
                vec3 local_rd = normalize(target.xyz / target.w);

                // 6-DoF head tracking transform
                vec3 world_ro = (u_hmd_pose * vec4(u_eye_pos, 1.0)).xyz;
                vec3 world_rd = normalize((u_hmd_pose * vec4(local_rd, 0.0)).xyz);

                // Transform ray into virtual monitor local space (plane at z = 0)
                vec3 scr_ro = (u_inv_screen_pose * vec4(world_ro, 1.0)).xyz;
                vec3 scr_rd = normalize((u_inv_screen_pose * vec4(world_rd, 0.0)).xyz);

                vec3 color = vec3(0.02, 0.02, 0.025); // Dark room void

                if (scr_rd.z < -1e-5) {
                    float t = -scr_ro.z / scr_rd.z;
                    if (t > 0.0) {
                        vec3 hit = scr_ro + scr_rd * t;
                        if (abs(hit.x) <= u_screen_half_size.x && abs(hit.y) <= u_screen_half_size.y) {
                            vec2 uv = vec2(
                                (hit.x / u_screen_half_size.x) * 0.5 + 0.5,
                                0.5 - (hit.y / u_screen_half_size.y) * 0.5
                            );

                            // Phase 1: Flat plane projection (Phase 2 replaces/warps `uv` via tex_depth here)
                            color = texture(tex_screen, uv).rgb;

                            // Crisp procedural pointer overlay (DXGI omits hardware cursor)
                            if (u_cursor_visible > 0.5) {
                                vec2 d = (uv - u_cursor_uv) * u_screen_res;
                                if (d.x >= -2.0 && d.x <= 16.0 && d.y >= -2.0 && d.y <= 21.0) {
                                    bool in_fill = (d.x >= 0.0 && d.y >= d.x && d.y <= (18.0 - 0.3846 * d.x));
                                    bool in_edge = (d.x >= -1.5 && d.x <= 14.5 && d.y >= (d.x - 2.0) && d.y <= (19.5 - 0.3846 * d.x));
                                    if (in_fill) {
                                        color = vec3(1.0);
                                    } else if (in_edge) {
                                        color = vec3(0.0);
                                    }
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

    screen_dist = SCREEN_DISTANCE_M
    screen_width = SCREEN_WIDTH_M
    inv_screen_bytes = make_screen_inv_matrix((0.0, SCREEN_HEIGHT_OFFSET_M, -screen_dist), 0.0)
    last_hmd_mat = np.eye(4, dtype=np.float32)
    hmd_pose_bytes = last_hmd_mat.tobytes()

    show_mirror = True
    show_cursor = True
    poses = []
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    inv_screen_bytes = recenter_screen_to_hmd(last_hmd_mat, screen_dist)
                elif event.key == pygame.K_m:
                    show_mirror = not show_mirror
                elif event.key == pygame.K_c:
                    show_cursor = not show_cursor
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_UP):
                    screen_width = min(6.0, screen_width + 0.2)
                elif event.key in (pygame.K_MINUS, pygame.K_DOWN):
                    screen_width = max(1.0, screen_width - 0.2)

        # Upload desktop texture ONLY when DXGI delivers a changed frame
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

        aspect = tex_w / float(tex_h)
        half_w = screen_width * 0.5
        half_h = (screen_width / aspect) * 0.5

        cursor_uv, cursor_vis = get_cursor_uv(mon_left, mon_top, tex_w, tex_h)
        if not show_cursor:
            cursor_vis = 0.0

        screen_tex.use(location=0)
        prog["tex_screen"].value = 0
        prog["u_hmd_pose"].write(hmd_pose_bytes)
        prog["u_inv_screen_pose"].write(inv_screen_bytes)
        prog["u_screen_half_size"].value = (half_w, half_h)
        prog["u_screen_res"].value = (float(tex_w), float(tex_h))
        prog["u_cursor_uv"].value = cursor_uv
        prog["u_cursor_visible"].value = cursor_vis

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

        # --- PASS 3: DESKTOP MIRROR (optional; press M to disable and save fillrate) ---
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

    capturer.stop()
    openvr.shutdown()
    pygame.quit()


if __name__ == "__main__":
    main()
