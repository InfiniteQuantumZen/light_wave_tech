import ctypes
import ctypes.wintypes
import threading
import time
import numpy as np

try:
    import torch
    HAS_TORCH_CUDA = torch.cuda.is_available()
except ImportError:
    torch = None
    HAS_TORCH_CUDA = False

# Prefer rapidshot; fallback to dxcam
try:
    import rapidshot as dx_cap
    USING_RAPIDSHOT = True
except ImportError:
    import dxcam as dx_cap
    USING_RAPIDSHOT = False

# ==========================================
# WIN32 HELPERS (DPI, CURSOR, OVERLAY, CAPTURE EXCLUSION)
# ==========================================
user32 = ctypes.windll.user32

WDA_EXCLUDEFROMCAPTURE = 0x00000011
CURSOR_SHOWING = 0x00000001

GWL_STYLE = -16
GWL_EXSTYLE = -20

WS_CAPTION = 0x00C00000
WS_THICKFRAME = 0x00040000
WS_MINIMIZEBOX = 0x00020000
WS_MAXIMIZEBOX = 0x00010000
WS_SYSMENU = 0x00080000
WS_OVERLAPPED_CHROME = WS_CAPTION | WS_THICKFRAME | WS_MINIMIZEBOX | WS_MAXIMIZEBOX | WS_SYSMENU

WS_EX_TOPMOST = 0x00000008
WS_EX_TRANSPARENT = 0x00000020
WS_EX_LAYERED = 0x00080000
LWA_ALPHA = 0x00000002

HWND_TOP = ctypes.wintypes.HWND(0)
HWND_TOPMOST = ctypes.wintypes.HWND(-1)
HWND_NOTOPMOST = ctypes.wintypes.HWND(-2)

SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_FRAMECHANGED = 0x0020
SWP_SHOWWINDOW = 0x0040
SWP_NOOWNERZORDER = 0x0200

VK_ESCAPE = 0x1B
VK_F2 = 0x71

user32.GetWindowLongW.argtypes = [ctypes.wintypes.HWND, ctypes.c_int]
user32.GetWindowLongW.restype = ctypes.wintypes.LONG
user32.SetWindowLongW.argtypes = [ctypes.wintypes.HWND, ctypes.c_int, ctypes.wintypes.LONG]
user32.SetWindowLongW.restype = ctypes.wintypes.LONG
user32.SetLayeredWindowAttributes.argtypes = [
    ctypes.wintypes.HWND, ctypes.wintypes.COLORREF, ctypes.c_ubyte, ctypes.wintypes.DWORD
]
user32.SetLayeredWindowAttributes.restype = ctypes.wintypes.BOOL
user32.SetWindowPos.argtypes = [
    ctypes.wintypes.HWND, ctypes.wintypes.HWND,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint
]
user32.SetWindowPos.restype = ctypes.wintypes.BOOL
user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
user32.GetAsyncKeyState.restype = ctypes.c_short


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


def set_window_clickthrough(hwnd, enabled, topmost=True):
    h = ctypes.wintypes.HWND(hwnd)
    ex_style = user32.GetWindowLongW(h, GWL_EXSTYLE)
    if enabled:
        new_ex = ex_style | WS_EX_LAYERED | WS_EX_TRANSPARENT
        if topmost:
            new_ex |= WS_EX_TOPMOST
        user32.SetWindowLongW(h, GWL_EXSTYLE, new_ex)
        user32.SetLayeredWindowAttributes(h, 0, 255, LWA_ALPHA)
        z_order = HWND_TOPMOST if topmost else HWND_TOP
        user32.SetWindowPos(h, z_order, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_FRAMECHANGED | SWP_SHOWWINDOW)
    else:
        new_ex = ex_style & ~(WS_EX_TRANSPARENT | WS_EX_LAYERED | WS_EX_TOPMOST)
        user32.SetWindowLongW(h, GWL_EXSTYLE, new_ex)
        user32.SetWindowPos(h, HWND_NOTOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_FRAMECHANGED | SWP_SHOWWINDOW)
    exclude_window_from_capture(hwnd)


def toggle_borderless_fullscreen(hwnd, fullscreen, monitor_rect, saved_state=None, topmost=False):
    h = ctypes.wintypes.HWND(hwnd)
    mon_left, mon_top, mon_w, mon_h = monitor_rect
    if fullscreen:
        rect = RECT()
        user32.GetWindowRect(h, ctypes.byref(rect))
        style = user32.GetWindowLongW(h, GWL_STYLE)
        saved = (style, rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top)
        user32.SetWindowLongW(h, GWL_STYLE, style & ~WS_OVERLAPPED_CHROME)
        z_order = HWND_TOPMOST if topmost else HWND_TOP
        user32.SetWindowPos(
            h, z_order, mon_left, mon_top, mon_w, mon_h,
            SWP_FRAMECHANGED | SWP_NOOWNERZORDER | SWP_SHOWWINDOW
        )
        return saved, (mon_w, mon_h)
    else:
        if saved_state is not None:
            style, x, y, w, h_win = saved_state
        else:
            style = user32.GetWindowLongW(h, GWL_STYLE) | WS_OVERLAPPED_CHROME
            w, h_win = min(1280, mon_w - 80), min(720, mon_h - 80)
            x, y = mon_left + 40, mon_top + 40
        user32.SetWindowLongW(h, GWL_STYLE, style)
        z_order = HWND_TOPMOST if topmost else HWND_NOTOPMOST
        user32.SetWindowPos(
            h, z_order, x, y, w, h_win,
            SWP_FRAMECHANGED | SWP_NOOWNERZORDER | SWP_SHOWWINDOW
        )
        crect = RECT()
        user32.GetClientRect(h, ctypes.byref(crect))
        return None, (max(1, crect.right - crect.left), max(1, crect.bottom - crect.top))


class GlobalHotkeyPoller:
    def __init__(self):
        self._prev = {}

    def sync(self, vk_code):
        self._prev[vk_code] = bool(user32.GetAsyncKeyState(vk_code) & 0x8000)

    def just_pressed(self, vk_code):
        down = bool(user32.GetAsyncKeyState(vk_code) & 0x8000)
        prev = self._prev.get(vk_code, False)
        self._prev[vk_code] = down
        return down and not prev


# ==========================================
# NON-BLOCKING CAPTURE THREAD (GPU ZERO-COPY + CPU FALLBACK)
# ==========================================
class DesktopCapturer:
    def __init__(self, monitor_idx=0, capture_backend="dxgi", prefer_gpu=True, fallback_wh=None):
        self.monitor_idx = monitor_idx
        self.capture_backend = capture_backend
        self.prefer_gpu = bool(prefer_gpu)
        self.fallback_wh = fallback_wh
        self.lock = threading.Lock()
        self.latest_frame = None
        self.latest_event = None
        self.latest_is_gpu = False
        self.frame_size = None
        self.frame_seq = 0
        self.capture_fps = 0.0
        self.gpu_active = False
        self.running = True
        self.ready_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _create_camera(self):
        kwargs = {"output_idx": self.monitor_idx, "output_color": "BGRA"}
        if USING_RAPIDSHOT:
            kwargs["pool_output"] = False
            if self.capture_backend == "wgc":
                kwargs["backend"] = "wgc"
        elif self.capture_backend == "wgc":
            kwargs["backend"] = "winrt"

        try:
            return dx_cap.create(**kwargs)
        except TypeError:
            kwargs.pop("backend", None)
            return dx_cap.create(**kwargs)

    @staticmethod
    def _release_frame(frame):
        try:
            if hasattr(frame, "release"):
                frame.release()
        except Exception:
            pass

    @staticmethod
    def _frame_wh(frame, camera, fallback_wh):
        fw = getattr(frame, "width", None)
        fh = getattr(frame, "height", None)
        if (fw is None or fh is None) and hasattr(frame, "shape") and len(frame.shape) >= 2:
            fh, fw = frame.shape[0], frame.shape[1]
        if fw is None or fh is None:
            fw = getattr(camera, "width", None)
            fh = getattr(camera, "height", None)
        if (fw is None or fh is None) and fallback_wh is not None:
            fw, fh = fallback_wh
        return int(fw), int(fh)

    @staticmethod
    def _build_gpu_converter(frame, w, h):
        try:
            return dx_cap.GpuConverter(
                frame, (w, h), dtype="uint8", layout="nhwc", bgr=True, normalize=False
            )
        except TypeError:
            return dx_cap.GpuConverter(frame, (w, h), dtype="uint8", layout="nhwc", bgr=True)

    def _run(self):
        camera = self._create_camera()
        fps_t0 = time.perf_counter()
        fps_count = 0

        can_try_gpu = (
            self.prefer_gpu
            and USING_RAPIDSHOT
            and HAS_TORCH_CUDA
            and hasattr(camera, "grab_frame")
            and hasattr(dx_cap, "GpuConverter")
        )

        converter = None
        conv_wh = None
        conv_gen = getattr(camera, "generation", 0)
        cap_stream = None
        ring_slots = None
        ring_events = None
        ring_idx = 0

        if can_try_gpu:
            torch.cuda.set_device(0)
            cap_stream = torch.cuda.Stream()

        try:
            while self.running:
                if can_try_gpu:
                    try:
                        frame_obj = camera.grab_frame()
                    except Exception as e:
                        print(f"[Capture] GPU grab_frame unavailable ({e}); switching to CPU grab().")
                        can_try_gpu = False
                        self.gpu_active = False
                        converter = None
                        continue

                    if frame_obj is not None:
                        try:
                            cur_gen = getattr(camera, "generation", 0)
                            fw, fh = self._frame_wh(frame_obj, camera, self.fallback_wh)
                            if converter is None or conv_wh != (fw, fh) or cur_gen != conv_gen:
                                converter = self._build_gpu_converter(frame_obj, fw, fh)
                                conv_wh = (fw, fh)
                                conv_gen = cur_gen
                                ring_slots = [
                                    torch.empty((fh, fw, 4), dtype=torch.uint8, device="cuda")
                                    for _ in range(3)
                                ]
                                ring_events = [torch.cuda.Event() for _ in range(3)]

                            tensor_out = converter.process(frame_obj)
                            gpu_view = tensor_out.to_torch()
                            if gpu_view.ndim == 4:
                                gpu_view = gpu_view[0]
                            h, w = int(gpu_view.shape[0]), int(gpu_view.shape[1])

                            if (h, w) != (fh, fw):
                                ring_slots = [
                                    torch.empty((h, w, 4), dtype=torch.uint8, device="cuda")
                                    for _ in range(3)
                                ]
                        except Exception as e:
                            print(f"[Capture] RapidShot GpuConverter fallback to CPU ({e}).")
                            can_try_gpu = False
                            self.gpu_active = False
                            converter = None
                            ring_slots = None
                            continue
                        finally:
                            self._release_frame(frame_obj)

                        slot = ring_slots[ring_idx]
                        ev = ring_events[ring_idx]
                        with torch.cuda.stream(cap_stream):
                            slot.copy_(gpu_view)
                            ev.record(cap_stream)
                        ring_idx = (ring_idx + 1) % 3

                        self.gpu_active = True
                        with self.lock:
                            self.latest_frame = slot
                            self.latest_event = ev
                            self.latest_is_gpu = True
                            self.frame_size = (w, h)
                            self.frame_seq += 1
                        self.ready_event.set()

                        fps_count += 1
                        now = time.perf_counter()
                        if now - fps_t0 >= 0.5:
                            self.capture_fps = fps_count / (now - fps_t0)
                            fps_t0 = now
                            fps_count = 0

                        time.sleep(0.001)
                    else:
                        time.sleep(0.001)
                else:
                    frame = camera.grab()
                    if frame is not None:
                        h, w = frame.shape[:2]
                        self.gpu_active = False
                        with self.lock:
                            self.latest_frame = frame
                            self.latest_event = None
                            self.latest_is_gpu = False
                            self.frame_size = (w, h)
                            self.frame_seq += 1
                        self.ready_event.set()

                        fps_count += 1
                        now = time.perf_counter()
                        if now - fps_t0 >= 0.5:
                            self.capture_fps = fps_count / (now - fps_t0)
                            fps_t0 = now
                            fps_count = 0

                        time.sleep(0.002)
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
            ev = self.latest_event
            is_gpu = self.latest_is_gpu
            self.latest_frame = None
            self.latest_event = None
            return frame, ev, self.frame_size, self.frame_seq, is_gpu

    def stop(self):
        self.running = False
        self.thread.join(timeout=1.5)
