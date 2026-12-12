# light_wave_tech_v1.1.13.py

"""
∎ 2026-12-09:
- Did some code refactoring:
  - Created audio_manager.py and migrated related code there, including 
    class SongRatingManager and various audio/song/dsp/eq functions.

  - Created video_manager.py and migrated related code there, including
    class FastVideoClip and various video processing functions.

  - Created haptics_manager.py and migrated xbox-controller/hf8-seat related 
    code there, including classes HF8SerialRumble, XboxControllerRumble.

  - Created console_manager.py and migrated console related code there,
    including classes PygameConsole, FileStreamConsole.
"""

"""
INSTALLATION/SETUP NOTES:
-------------------------
conda create -n light_wave_tech python=3.10
conda activate light_wave_tech
pip install pygame-ce
pip install opencv-python
pip install pandas
pip install scipy
pip install mutagen
pip install moderngl
pip install pillow
pip install pyloudnorm
pip install sounddevice
pip install soundfile

- THESE ARE NEEDED FOR STEREOWIDENER:
pip install matplotlib
pip install loguru
pip install sympy
pip install pyfar

- THESE ARE NEEDED FOR Qiskit:
pip install qiskit qiskit-aer 
https://github.com/Qiskit/qiskit-aer/blob/main/CONTRIBUTING.md#building-with-gpu-support

>>> >> USE THIS: 
conda activate light_wave_tech

IMPROVEMENT(S) / NOTES:
-----------------------

1.) IF "black screen" in some shader effect, most likely time issue
in such case add this for replacement: float localTime = mod(iTime, 6.0);

# >>> GPU COMPOSITION michael. AI STUDIO
# >>> https://aistudio.google.com/u/1/prompts/1szFxnGrEKhjbHy9xREAlQp6EapdCLKcN
# >>> VR R&D michael. AI STUDIO
# >>> https://aistudio.google.com/u/1/prompts/1ShDZkQ3-S555cigxgHORuEv2hQSyMzZX

"""

#______________________________________________________________________________________________________
#___IMPORTS____________________________

import helper_functions
import shader_manager
import audio_manager
import video_manager
import haptics_manager
import console_manager

import pygame
import pygame.freetype
import statistics
import traceback
import random
import json
import time
import gc
import os
import sys
import cv2
import csv
import glob
import math
import moderngl
import numpy as np
import sounddevice as sd
from collections import Counter

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from concurrent.futures import ProcessPoolExecutor
import threading
import queue

#______________________________________________________________________________________________________
#___CONFIG_____________________________

class Config:
    def __init__(self, NSFW=False):
        self.NSFW = NSFW
        self.config_data: dict = {}
        self._load_config("config/filepaths.json")

    def _load_config(self, config_filepath: str):
        try:
            with open(config_filepath, 'r', encoding='utf-8') as f:
                # json.load directly parses the JSON object into a Python dictionary
                self.config_data = json.load(f)
            print(f"Loaded config from {config_filepath}.")
        except FileNotFoundError:
            print(f"Error: Config file not found at {config_filepath}")
        except json.JSONDecodeError:
            print(f"Error: Could not decode JSON from {config_filepath}")
        except Exception as e:
            print(f"An error occurred loading config {config_filepath}: {e}")

    def get(self, key: str, default=None):
        return self.config_data.get(key, default)

    def load_paths_from_cache(self):
        """
        Loads the previously saved directory path variables from a JSON cache file.
        """
        if self.NSFW:
            print("NSFW enabled")
            cache_filepath="config/preloaded_paths_cache_nsfw.json"
        else:
            cache_filepath="config/preloaded_paths_cache_normal.json"
            #cache_filepath="config/preloaded_paths_cache_minimal.json"

        if not os.path.exists(cache_filepath):
            raise FileNotFoundError(f"Cache file {cache_filepath} not found. Please run the save function first.")
        
        with open(cache_filepath, 'r', encoding='utf-8') as f:
            cache_data = json.load(f)
        
        return cache_data

#config = Config(NSFW=False)
#config_shader_path_glsl = config.get("shader_path", {}).get("shader_path_glsl")

config = None
config_shader_path_glsl = None

## Forces standard output to use UTF-8, avoiding crashes during redirection
#if sys.stdout.encoding != 'utf-8':
#    sys.stdout.reconfigure(encoding='utf-8')

#______________________________________________________________________________________________________
#___GENERAL_INIT_______________________

BLACK         = (0, 0, 0)
WHITE         = (255, 255, 255)
GOLD          = (240, 224, 8)
GRAY          = (240, 240, 255)
CYAN          = (8, 224, 240)
CYAN_LIGHT    = (130, 224, 240)
PINK          = (250, 34, 197)
MAGENTA       = (250, 34, 197)
MAGENTA_LIGHT = (255, 170, 255)
PURPLE        = (187, 34, 250)
GREEN         = (8, 240, 224)

THRESHOLD_BASS = 0.40
THRESHOLD_BASS_NEGATIVE = 0.40
THRESHOLD_BASS_POSITIVE = 0.50
THRESHOLD_SNARE = 0.40
THRESHOLD_HIHAT = 0.40


SHIFT_STATIC = 1
DEBUG = False
PLAYLIST = True
CONSOLE = True
CONSOLE_UPDATE_INTERVAL = 3  # 2 = ~20 Hz console updates, 3 = ~13 Hz

# The Grand Unification of the Lexicon
inspirational_words_combined = (
    helper_functions.inspirational_words_1 + 
    helper_functions.inspirational_words_2 + 
    helper_functions.inspirational_words_3_higher_harmonics
)

#______________________________________________________________________________________________________
#___QUANTUM_____________________________

#from qiskit import QuantumCircuit
#from qiskit_aer import AerSimulator
#from qiskit.circuit import ParameterVector

# 2026-10-30: 
#  QuantumBlackBox has been migrated out of the main file into its own tool
#  located at /TOOLS/quantum_blackbox. This functionality can be run "real-time"
#  before actual graphics run but due to limitations in windows GPU cannot be used
#  to calculate the vectors/wave probs; also WSL seemed to have trouble with qiskit,
#  and likewise in linux it wasn't quite easy to compile from source the CUDA support 
#  that seems to be a mixed bag of success for people... thus, precalc.

def quantum_black_box_xor_parity_check(binary_string):
    """True if odd number of 1s, False if even."""
    #print(f"# of 1's: {binary_string.count('1')}")
    return binary_string.count('1') % 2 != 0

def filter_through_quantum_black_box(available_neural_indices, num_quantum_items=500):
    # 1. Load quantum numpy data
    counts = np.load('DATA/quantum_json_batches/counts_data.npy')

    # 2. Get the integer indexes of strings that actually exist
    valid_indexes = np.nonzero(counts)[0]

    selected_neural_indices = []
    iter_num = 0

    # Iterate until the list is completely full
    while len(selected_neural_indices) < num_quantum_items-1:

        # 3. Make a random draw (without providing probabilities, they are treated equally)
        drawn_quantum_index = np.random.choice(valid_indexes)

        # 4. Convert back to string
        drawn_quantum_count = counts[drawn_quantum_index]

        #drawn_quantum_string = f"{drawn_quantum_index:024b}"
        #print(f"Randomly picked an existing item: {drawn_quantum_string}")
        #print(f"This item had a count of: {drawn_quantum_count}")

        # 5. If the condition is met, fill one spot in the list
        if drawn_quantum_count > 8: # threshold
            if available_neural_indices:
                # Pop an unused index and append it to our main list
                new_item = available_neural_indices.pop()
                selected_neural_indices.append(new_item)
            else:
                # Failsafe: if for some reason we run out of unique items
                break
        iter_num += 1

    print(f"TOTAL num_indices: {len(selected_neural_indices)}\n")
    return selected_neural_indices

#______________________________________________________________________________________________________
#___GLITCH_THINGIES____________________

from PIL import Image
from glitch_this import ImageGlitcher

def safe_glitch_left(frame, intensity, **kwargs):
    """
    Wraps the buggy glitch_this library. If it crashes, returns the unglitched frame.
    """
    try:
        local_glitcher = ImageGlitcher()
        return local_glitcher.glitch_array(frame, intensity, **kwargs)
    except ValueError: # Catches the NumPy broadcast error
        return frame

def safe_glitch_right(frame, intensity, **kwargs):
    try:
        local_glitcher = ImageGlitcher()
        return local_glitcher.glitch_array(frame, intensity, **kwargs)
    except ValueError: # Catches the NumPy broadcast error
        return frame

def safe_glitch_triune(frame, intensity, **kwargs):
    try:
        local_glitcher = ImageGlitcher()
        return local_glitcher.glitch_array(frame, intensity, **kwargs)
    except ValueError: # Catches the NumPy broadcast error
        return frame

#______________________________________________________________________________________________________
#___DISPLAY____________________________

def force_focus_pygame():
    if sys.platform != "win32":
        return
    configure_win32_prototypes()
    hwnd = pygame.display.get_wm_info()["window"]
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32

    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE

    fg_hwnd = user32.GetForegroundWindow()
    fg_thread = user32.GetWindowThreadProcessId(fg_hwnd, None) if fg_hwnd else 0
    cur_thread = kernel32.GetCurrentThreadId()

    if fg_hwnd != hwnd:
        if fg_thread and fg_thread != cur_thread:
            attached = bool(user32.AttachThreadInput(cur_thread, fg_thread, True))
            try:
                user32.BringWindowToTop(hwnd)
                user32.SetForegroundWindow(hwnd)
                user32.SetActiveWindow(hwnd)
                user32.SetFocus(hwnd)
            finally:
                if attached:
                    user32.AttachThreadInput(cur_thread, fg_thread, False)
        else:
            user32.BringWindowToTop(hwnd)
            user32.SetForegroundWindow(hwnd)
            user32.SetActiveWindow(hwnd)
            user32.SetFocus(hwnd)
    else:
        user32.SetActiveWindow(hwnd)
        user32.SetFocus(hwnd)

    pygame.event.pump()

def is_pygame_focused():
    if sys.platform == "win32":
        pygame.event.pump()
        hwnd = pygame.display.get_wm_info()["window"]
        return (
            ctypes.windll.user32.GetForegroundWindow() == hwnd
            and bool(pygame.key.get_focused())
        )
    pygame.event.pump()
    return pygame.key.get_focused()

#______________________________________________________________________________________________________
#___MULTIMONITOR_____________________________

import ctypes
from ctypes import wintypes
import struct
import logging
import faulthandler
from collections import deque
import multiprocessing as mp
from multiprocessing import shared_memory

TARGET_FPS = 75 #96 # SIDE MONITOR RESOLUTION L/R: 768x1024 @ 96 FPS
FLASH_SHADER_PATH = "DATA/shaders/music_video/v2/audio_responsive/beat_flash_v5.txt"
SYNC_FORMAT = "5d"  # (sim_time, sync0, sync1, sync2, running_flag)
SYNC_BYTES = struct.calcsize(SYNC_FORMAT)

def configure_win32_prototypes():
    if sys.platform != "win32":
        return
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32

    user32.SetProcessDPIAware.argtypes = []
    user32.SetProcessDPIAware.restype = wintypes.BOOL

    user32.GetForegroundWindow.argtypes = []
    user32.GetForegroundWindow.restype = wintypes.HWND

    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD

    kernel32.GetCurrentThreadId.argtypes = []
    kernel32.GetCurrentThreadId.restype = wintypes.DWORD

    user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
    user32.AttachThreadInput.restype = wintypes.BOOL

    user32.BringWindowToTop.argtypes = [wintypes.HWND]
    user32.BringWindowToTop.restype = wintypes.BOOL

    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    user32.SetForegroundWindow.restype = wintypes.BOOL

    user32.SetFocus.argtypes = [wintypes.HWND]
    user32.SetFocus.restype = wintypes.HWND

    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.ShowWindow.restype = wintypes.BOOL

    user32.SetActiveWindow.argtypes = [wintypes.HWND]
    user32.SetActiveWindow.restype = wintypes.HWND

    user32.AllowSetForegroundWindow.argtypes = [wintypes.DWORD]
    user32.AllowSetForegroundWindow.restype = wintypes.BOOL

    user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.GetWindowLongW.restype = wintypes.LONG

    user32.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.LONG]
    user32.SetWindowLongW.restype = wintypes.LONG

    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.IsIconic.restype = wintypes.BOOL

    user32.GetShellWindow.argtypes = []
    user32.GetShellWindow.restype = wintypes.HWND

    user32.GetDesktopWindow.argtypes = []
    user32.GetDesktopWindow.restype = wintypes.HWND

def get_monitor_rects():
    """
    Returns [(x, y, w, h), ...] for physical monitors with the primary monitor first.
    """
    if sys.platform != "win32":
        return []

    class MONITORINFOEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", wintypes.RECT),
            ("rcWork", wintypes.RECT),
            ("dwFlags", wintypes.DWORD),
            ("szDevice", wintypes.WCHAR * 32),
        ]

    MONITORINFOF_PRIMARY = 0x00000001
    MonitorEnumProc = ctypes.WINFUNCTYPE(
        wintypes.BOOL,
        wintypes.HMONITOR,
        wintypes.HDC,
        ctypes.POINTER(wintypes.RECT),
        wintypes.LPARAM,
    )

    monitors = []

    def _callback(hMonitor, hdcMonitor, lprcMonitor, dwData):
        info = MONITORINFOEXW()
        info.cbSize = ctypes.sizeof(MONITORINFOEXW)
        if ctypes.windll.user32.GetMonitorInfoW(hMonitor, ctypes.byref(info)):
            r = info.rcMonitor
            is_primary = bool(info.dwFlags & MONITORINFOF_PRIMARY)
            monitors.append((is_primary, (r.left, r.top, r.right - r.left, r.bottom - r.top)))
        return True

    user32 = ctypes.windll.user32
    user32.EnumDisplayMonitors.argtypes = [
        wintypes.HDC,
        ctypes.POINTER(wintypes.RECT),
        MonitorEnumProc,
        wintypes.LPARAM,
    ]
    user32.EnumDisplayMonitors.restype = wintypes.BOOL
    user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(MONITORINFOEXW)]
    user32.GetMonitorInfoW.restype = wintypes.BOOL

    cb = MonitorEnumProc(_callback)
    if not user32.EnumDisplayMonitors(None, None, cb, 0):
        return []

    monitors.sort(key=lambda item: not item[0])
    return [rect for _, rect in monitors]

def init_dpi_and_sdl__OLD_APPROACH():
    if sys.platform == "win32":
        configure_win32_prototypes()
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except AttributeError:
            pass
    # Prevent Windows from minimizing fullscreen windows when another monitor opens
    os.environ["SDL_VIDEO_MINIMIZE_ON_FOCUS_LOSS"] = "0"

def init_dpi_and_sdl():
    if sys.platform == "win32":
        configure_win32_prototypes()
        # Tell SDL2 to use native Per-Monitor V2 DPI and physical pixels before pygame.init()
        os.environ["SDL_WINDOWS_DPI_AWARENESS"] = "permonitorv2"
        os.environ["SDL_WINDOWS_DPI_SCALING"] = "0"
        try:
            # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4 (Win10 1703+ / Win11)
            user32 = ctypes.windll.user32
            user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
            user32.SetProcessDpiAwarenessContext.restype = wintypes.BOOL
            if not user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
                raise OSError("SetProcessDpiAwarenessContext failed")
        except (AttributeError, OSError):
            try:
                # Fallback: PROCESS_PER_MONITOR_DPI_AWARE = 2 (Win 8.1+)
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except (AttributeError, OSError):
                try:
                    ctypes.windll.user32.SetProcessDPIAware()
                except AttributeError:
                    pass
    # Prevent Windows from minimizing fullscreen windows when another monitor opens
    os.environ["SDL_VIDEO_MINIMIZE_ON_FOCUS_LOSS"] = "0"

def setup_crash_logger(name, filename):
    os.makedirs("logs", exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fh = logging.FileHandler(os.path.join("logs", filename), encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        logger.addHandler(fh)
    return logger

def flash_worker(shm_name: str, monitor_idx: int, width: int, height: int,
                 mon_x: int = None, mon_y: int = None, ready_event=None,
                 audio_path: str = None, main_pid: int = None):
    """
    Runs on a secondary physical monitor, synced to the main process's beat data.
    """
    logger = setup_crash_logger(f"flash_worker_{monitor_idx}", f"flash_worker_{monitor_idx}.log")
    ctx = prog = vao = shm = image_tex = audio_tex = None
    fault_file = None
    exit_reason = "unknown"

    try:
        os.makedirs("logs", exist_ok=True)
        fault_file = open(os.path.join("logs", f"flash_worker_{monitor_idx}_fault.log"), "a", encoding="utf-8")
        faulthandler.enable(file=fault_file, all_threads=True)

        logger.info("Starting flash_worker (display=%s, pid=%s, pos=(%s,%s), size=(%s,%s))",
                    monitor_idx, os.getpid(), mon_x, mon_y, width, height)

        init_dpi_and_sdl()
        if mon_x is not None and mon_y is not None:
            os.environ["SDL_VIDEO_WINDOW_POS"] = f"{mon_x},{mon_y}"

        pygame.init()

        # Borderless OpenGL avoids exclusive FULLSCREEN modeswitch/focus collisions
        flags = pygame.OPENGL | pygame.DOUBLEBUF | pygame.NOFRAME
        pygame.display.set_caption(f"Beat Flash - Display {monitor_idx}")
        if mon_x is not None and mon_y is not None:
            pygame.display.set_mode((width, height), flags, vsync=0)
        else:
            pygame.display.set_mode((width, height), flags, display=monitor_idx, vsync=0)

        pygame.mouse.set_visible(False)
        if sys.platform == "win32":
            configure_win32_prototypes()
            worker_hwnd = pygame.display.get_wm_info()["window"]
            user32 = ctypes.windll.user32
            GWL_EXSTYLE = -20
            WS_EX_TOOLWINDOW = 0x00000080
            WS_EX_NOACTIVATE = 0x08000000
            ex_style = user32.GetWindowLongW(worker_hwnd, GWL_EXSTYLE)
            user32.SetWindowLongW(
                worker_hwnd,
                GWL_EXSTYLE,
                ex_style | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
            )
            if main_pid is not None:
                user32.AllowSetForegroundWindow(main_pid)
        pygame.event.pump()

        ctx = moderngl.create_context()
        fb_w, fb_h = ctx.screen.size
        ctx.viewport = (0, 0, fb_w, fb_h)
        prog, vao = shader_manager.load_shadertoy(ctx, FLASH_SHADER_PATH)
        if "iResolution" in prog:
            prog["iResolution"].value = (float(fb_w), float(fb_h), 1.0)
        logger.info("flash_worker framebuffer (display=%s, fb=(%s,%s))", monitor_idx, fb_w, fb_h)

        shm = shared_memory.SharedMemory(name=shm_name)

        clock = pygame.time.Clock()
        fps_window = deque(maxlen=60)
        display_fps = last_hud_t = 0.0
        prev_frame_t = None

        if ready_event is not None:
            ready_event.set()
        logger.info("flash_worker ready (display=%s)", monitor_idx)

        if "iChannel0" in prog:
            #image_tex = shader_manager.Texture(ctx, "RGBAnoise_medium_256x256.png")
            #image_tex = shader_manager.Texture(ctx, "RGBAnoise_large_512x512.png")
            image_tex = shader_manager.Texture(ctx, "RGBAnoise_extra_large_1024x1024.png")
            prog["iChannel0"].value = 0

        if audio_path and "iChannel3" in prog:
            audio_tex = shader_manager.AudioTexture(ctx, audio_path)
            prog["iChannel3"].value = 3

        while True:
            # Pump events so Windows doesn't mark the secondary window as Not Responding
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (hasattr(pygame, "WINDOWCLOSE") and event.type == pygame.WINDOWCLOSE):
                    exit_reason = f"pygame_event_{event.type}"
                    logger.warning("flash_worker on display %s received event=%s", monitor_idx, event)
                    return

            unpacked = struct.unpack_from(SYNC_FORMAT, shm.buf, 0)
            sim_time, sync0, sync1, sync2, is_running = unpacked
            if is_running < -0.5:
                exit_reason = f"shm_stop_signal unpacked={unpacked}"
                logger.info("flash_worker stopping on shm signal (display=%s): %s", monitor_idx, unpacked)
                break
            elif is_running < 0.5:
                logger.warning("Ignored unexpected non-running shm value (display=%s): %s", monitor_idx, unpacked)
                continue

            ctx.clear(0.0, 0.0, 0.0)
            if "iTime" in prog: prog["iTime"].value = sim_time
            if "iFPS" in prog: prog["iFPS"].value = display_fps
            if "iMusicSync0" in prog: prog["iMusicSync0"].value = sync0
            if "iMusicSync1" in prog: prog["iMusicSync1"].value = sync1
            if "iMusicSync2" in prog: prog["iMusicSync2"].value = sync2

            if image_tex is not None:
                image_tex.update(sim_time)
                image_tex.use(location=0)

            if audio_tex is not None:
                audio_tex.update(sim_time)
                audio_tex.use(location=3)

            vao.render(moderngl.TRIANGLE_STRIP)
            pygame.display.flip()
            clock.tick(TARGET_FPS)
 
            now = time.perf_counter()
            if prev_frame_t is not None:
                dt = now - prev_frame_t
                if dt > 0.0:
                    fps_window.append(dt)
                    if now - last_hud_t >= 0.25:
                        display_fps = len(fps_window) / sum(fps_window)
                        last_hud_t = now
            else:
                last_hud_t = now
            prev_frame_t = now

    except BaseException as exc:
        exit_reason = f"exception:{type(exc).__name__}"
        logger.exception("Unhandled BaseException in flash_worker (display=%s)", monitor_idx)
    finally:
        logger.info("flash_worker entering finally (display=%s, reason=%s)", monitor_idx, exit_reason)
        if ready_event is not None and not ready_event.is_set():
            ready_event.set()
        if vao is not None:
            vao.release()
        if prog is not None:
            prog.release()
        if image_tex is not None:
            image_tex.release()
        if audio_tex is not None:
            audio_tex.release()
        if ctx is not None:
            ctx.release()
        if shm is not None:
            shm.close()
        pygame.quit()
        if fault_file is not None:
            faulthandler.disable()
            fault_file.close()

#______________________________________________________________________________________________________
#___JSON_______________________________

def validate_index(idx, ceiling):
    """
    Checks if index is below ceiling. If not, halves it and checks again.
    Returns the valid index, or None if it still exceeds the ceiling.
    """
    while idx > ceiling-1:
        if idx == 0:
            break 
        idx = idx // 2
        
    if idx <= ceiling:
        #print(f"idx: {idx}")
        return idx
    else:
        return None

def load_neural_indices_json(filepath, ceiling=None):
    try:
        print(f"Loading neural_indices from {filepath}")
        helper_functions.Log_Neural_Indices_JSON(filepath)

        # 2026-10-10: ADDED THIS TO ACCOUNT FOR 120K INDEX RANGE
        with open(filepath, 'r') as f:
            indices = json.load(f)

            # If a ceiling is provided, filter the list
            if ceiling is not None:
                filtered_indices = []
                for idx in indices:
                    valid_idx = validate_index(idx, ceiling)
                    if valid_idx is not None:
                        filtered_indices.append(valid_idx)
                
                # Optional: Let the user know how many indices were filtered out
                if len(filtered_indices) < len(indices):
                    print(f"Filtered out {len(indices) - len(filtered_indices)} out-of-bounds indices.")

                return filtered_indices
            else:
                return indices

    except json.JSONDecodeError as e:
        # This triggers if the file was corrupted on the drive!
        print(f"CORRUPTION DETECTED: The file {filepath} is not valid JSON.")
        print(f"Specific error: {e}")
        return None
    except FileNotFoundError:
        print("File not found.")
        return None

#______________________________________________________________________________________________________
#___BACKGROUND THREAD FUNCTIONS________

# Part of 2026-10-03 OPTIMIZED APPROACH... called in main loop
cv2.setNumThreads(0)
resize_frame_arr_buffer_cache = {}

def video_loader_worker(filenames, video_queue, stop_event):
    for fname in filenames:
        if stop_event.is_set():
            break
        try:
            clip = video_manager.FastVideoClip(fname)
            while not stop_event.is_set():
                try:
                    video_queue.put((fname, clip), timeout=0.1)
                    break
                except queue.Full:
                    continue
            else:
                # stop_event triggered before this clip could be queued
                video_manager.safe_close_clip(clip)
                break
        except Exception as e:
            print(f"[ERROR] Failed to load {fname}: {e}")

    if not stop_event.is_set():
        while not stop_event.is_set():
            try:
                video_queue.put((None, None), timeout=0.1)
                break
            except queue.Full:
                continue

def drain_video_queue(video_queue):
    while True:
        try:
            item = video_queue.get_nowait()
        except queue.Empty:
            break

        if isinstance(item, tuple) and len(item) == 2:
            _, cached_clip = item
        else:
            cached_clip = item

        if cached_clip is not None:
            video_manager.safe_close_clip(cached_clip)

#______________________________________________________________________________________________________________
#___MAIN_LOOP_FUNCTION_________________

def play_video_fullscreen(video_filenames_left, video_filenames_right, audio_path, playlist_index=0, playlist_type="CORE"):
    if sys.platform == "win32":
        # ES_CONTINUOUS | ES_DISPLAY_REQUIRED | ES_SYSTEM_REQUIRED
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000003)

    main_logger = setup_crash_logger("main", "main_crash.log")
    multimonitor_support = False
    shm = None
    workers = []
    sim_time = 0.0
    dead_workers_logged = set()
    orig_stdout = sys.stdout
    exit_signal = False

    try:
        #______________________________________________________________________________________________________
        #___DISPLAY____________________________

        if not pygame.display.get_init():
            pygame.display.init()
        desktop_sizes = pygame.display.get_desktop_sizes()
        monitor_rects = get_monitor_rects()
        print(f"Detected monitors (SDL): {desktop_sizes}")
        print(f"Detected monitors (Win32): {monitor_rects}")
        multimonitor_support = (len(monitor_rects) > 1) or (len(desktop_sizes) > 1)

        if monitor_rects:
            mon0_x, mon0_y, SCREEN_WIDTH, SCREEN_HEIGHT = monitor_rects[0]
            os.environ["SDL_VIDEO_WINDOW_POS"] = f"{mon0_x},{mon0_y}"
            flags = pygame.OPENGL | pygame.DOUBLEBUF | pygame.NOFRAME
        elif desktop_sizes:
            SCREEN_WIDTH, SCREEN_HEIGHT = desktop_sizes[0]
            flags = pygame.OPENGL | pygame.DOUBLEBUF | (pygame.NOFRAME if multimonitor_support else pygame.FULLSCREEN)
        else:
            SCREEN_WIDTH, SCREEN_HEIGHT = 3440, 1440
            flags = pygame.OPENGL | pygame.DOUBLEBUF | pygame.FULLSCREEN

        # 2026-11-30: Needed to force focus on pygame window for the song rating to work correctly.
        term_hwnd = None
        if sys.platform == "win32" and playlist_index == 0:
            configure_win32_prototypes()
            user32 = ctypes.windll.user32
            cand_hwnd = user32.GetForegroundWindow()
            if cand_hwnd and cand_hwnd not in (user32.GetShellWindow(), user32.GetDesktopWindow()):
                term_hwnd = cand_hwnd

        # Create primary OpenGL window and focus it FIRST before spawning secondary workers
        pygame.display.set_caption("Lightwave Tech")
        screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT), flags, vsync=1)
        os.environ.pop("SDL_VIDEO_WINDOW_POS", None)
        pygame.mouse.set_visible(False)

        if term_hwnd and sys.platform == "win32":
            hwnd = pygame.display.get_wm_info()["window"]
            if term_hwnd != hwnd:
                user32.ShowWindow(term_hwnd, 6)  # SW_MINIMIZE
        force_focus_pygame()

        screen_info = pygame.display.Info()
        actual_width, actual_height = screen_info.current_w, screen_info.current_h
        print(f"actual_width: {actual_width}")
        print(f"actual_height: {actual_height}")

        # --- multimonitor ---
        if multimonitor_support:
            shm = shared_memory.SharedMemory(create=True, size=SYNC_BYTES)
            struct.pack_into(SYNC_FORMAT, shm.buf, 0, 0.0, 0.0, 0.0, 0.0, 1.0)

            ready_events = []
            if monitor_rects:
                for mon_idx in range(1, len(monitor_rects)):
                    mon_x, mon_y, w, h = monitor_rects[mon_idx]
                    ev = mp.Event()
                    p = mp.Process(
                        target=flash_worker,
                        args=(shm.name, mon_idx, w, h, mon_x, mon_y, ev, audio_path, os.getpid()),
                        daemon=True,
                    )
                    p.start()
                    workers.append((mon_idx, p))
                    ready_events.append(ev)
            else:
                for mon_idx in range(1, len(desktop_sizes)):
                    w, h = desktop_sizes[mon_idx]
                    ev = mp.Event()
                    p = mp.Process(
                        target=flash_worker,
                        args=(shm.name, mon_idx, w, h, None, None, ev, audio_path, os.getpid()),
                        daemon=True,
                    )
                    p.start()
                    workers.append((mon_idx, p))
                    ready_events.append(ev)

            # Poll while pumping events so Windows doesn't mark the main window unresponsive
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline:
                pygame.event.pump()
                if all(ev.is_set() or not proc.is_alive() for ev, (_, proc) in zip(ready_events, workers)):
                    break
                time.sleep(0.02)

            force_focus_pygame()
        # ---

        #______________________________________________________________________________________________________
        #___MASK_______________________________

        # Initialize this ONCE before your main game/render loop
        mask_base_folder = config.get("image_filepaths", {}).get("mask_layer_folder")

        def _load_mask(filename):
            img = pygame.image.load(f"{mask_base_folder}/{filename}").convert_alpha()
            if img.get_size() != (SCREEN_WIDTH, SCREEN_HEIGHT):
                img = pygame.transform.smoothscale(img, (SCREEN_WIDTH, SCREEN_HEIGHT))
            return img

        mask_filepath_1 = "console_circuitry_layer_matrix_v3_1440p.png"
        mask_image_1 = _load_mask(mask_filepath_1)

        mask_filepath_2 = "v2_2nd_layer_circuitry_layer_1440p.png"
        mask_image_2 = _load_mask(mask_filepath_2)

        mask_filepath_3 = "console_circuitry_layer_matrix_v7_1440p_shader_ui.png"
        mask_image_3_shader_ui = _load_mask(mask_filepath_3)

        mask_filepath_4 = "console_circuitry_layer_matrix_v3_1440p_shader_ui_2.png"
        mask_image_4_shader_ui = _load_mask(mask_filepath_4)

        u_enable_outro = 0 # bool value to shader

        #______________________________________________________________________________________________________
        #___FONT_&_MATRIX______________________

        #my_font = pygame.font.Font("unifont-17.0.03.otf", 24)

        #matrix_chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!@#$%^&*()_+-=[]{}|;:,.<>?/'  # Customizable char set
        matrix_chars = """ησιηεak̲a͆s̲h̷r̼eͦc̶oͦr̸d̷s̴主קוהלתΛΥΦΜὩαωγ׆Ę͝└▹♪μ⋈≢x∞≈Ψ√Δ∴{ΣΨΦαφωαγëΦ∞Ω=α+ωℵ≠ℵ^ℵ∑+Ωa1Δ(ωᵢⱼ<|Ω|α|ASωₛNOUS;ω⊟▲⎓◌ø⪖⩖(⇌ς)☉=Ψξ⊹⋆∂(λaλα⚛{αω{Δ}⚤Ξ={π{ΔΔΞΣΞ⊬Ω♂♀ოєĩĩєv=λfΨ=mΨƒλΩΣδ{Δαωℵ₀∨∞ℵ→π∑=Πkᵢ=R_iΦ=∮E⋅dℓ∮SB⋅dAμλOτEгEnTSΤρεαNSέԳþᚫᛝᚫᚷᚱ∇ΔƤƔ⇀∮Ϭ⩓∫μлε∑ƈ⊥Ƨψϗ⍶〈⩰⩱ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!@#$%^&*()_+-=[]{}|;:,.<>"""
        overlay_color_1 = (0, 255, 0, 200)  # Green with 50% alpha (0-255); adjust for subtlety
        overlay_color_2 = (240, 70, 195, 200)  # Green with 50% alpha (0-255); adjust for subtlety

        # Font setup (adjust size/path as needed; use None for default system font)
        #font = pygame.font.SysFont("Arial", 24)
        debug_font = pygame.font.SysFont("Arial", 24)

        """font = pygame.font.SysFont('courier', 25)
        large_font = pygame.font.SysFont("Arial", 120)
        small_font = pygame.font.SysFont("Arial", 50)
        tiny_font  = pygame.font.SysFont("Arial", 25)

        font_1 = pygame.font.SysFont('courier', 16, bold=True)
        font_2 = pygame.font.SysFont('courier', 18, bold=True)
        font_3 = pygame.font.SysFont('courier', 20, bold=True)
        font_4 = pygame.font.SysFont('courier', 22, bold=True)
        font_5 = pygame.font.SysFont('courier', 24, bold=True)
        font_6 = pygame.font.SysFont('courier', 26, bold=True)
        font_7 = pygame.font.SysFont('courier', 28, bold=True)
        font_8 = pygame.font.SysFont('courier', 30, bold=True)
        font_9 = pygame.font.SysFont('courier', 32, bold=True)"""

        font = pygame.font.Font("unifont-17.0.03.otf", 25)
        large_font = pygame.font.Font("unifont-17.0.03.otf", 120)
        small_font = pygame.font.Font("unifont-17.0.03.otf", 50)
        tiny_font  = pygame.font.Font("unifont-17.0.03.otf", 25)

        font_1 = pygame.font.Font("unifont-17.0.03.otf", 16)
        font_2 = pygame.font.Font("unifont-17.0.03.otf", 18)
        font_3 = pygame.font.Font("unifont-17.0.03.otf", 20)
        font_4 = pygame.font.Font("unifont-17.0.03.otf", 22)
        font_5 = pygame.font.Font("unifont-17.0.03.otf", 24)
        font_6 = pygame.font.Font("unifont-17.0.03.otf", 26)
        font_7 = pygame.font.Font("unifont-17.0.03.otf", 28)
        font_8 = pygame.font.Font("unifont-17.0.03.otf", 30)
        font_9 = pygame.font.Font("unifont-17.0.03.otf", 32)

        MATRIX_GLYPH_CACHE = {1: {}, 2: {}}
        matrix_fonts_list = [font_1, font_2, font_3, font_4, font_5, font_6, font_7, font_8, font_9]

        print("Pre-rendering Matrix Glyphs...")
        for f_idx, fnt in enumerate(matrix_fonts_list):
            MATRIX_GLYPH_CACHE[1][f_idx] = {}
            MATRIX_GLYPH_CACHE[2][f_idx] = {}
            for char in set(matrix_chars):
                # Cache Color 1
                surf1 = fnt.render(char, True, overlay_color_1[:3]).convert_alpha()
                surf1.set_alpha(overlay_color_1[3])
                MATRIX_GLYPH_CACHE[1][f_idx][char] = surf1
        
                # Cache Color 2
                surf2 = fnt.render(char, True, overlay_color_2[:3]).convert_alpha()
                surf2.set_alpha(overlay_color_2[3])
                MATRIX_GLYPH_CACHE[2][f_idx][char] = surf2

        SYSFONT_CACHE = {}
        def get_sysfont(name, size):
            key = (name, size)
            if key not in SYSFONT_CACHE:
                SYSFONT_CACHE[key] = pygame.font.SysFont(name, size)
            return SYSFONT_CACHE[key]

        #______________________________________________________________________________________________________
        #___CONSOLE_INIT_______________
        if CONSOLE:
            # Initialize filestream_console
            console_filestream = console_manager.FileStreamConsole(
                "DATA/console_filestream_data.txt", 
                max_history=100
            )

            # Initialize console catcher and overwrite sys.stdout            
            console_stdout = console_manager.PygameConsole()
            sys.stdout = console_stdout

            # Setup the console font
            console_font_1 = pygame.font.SysFont("Consolas", 12)
            console_font_2 = pygame.font.SysFont("Consolas", 22)
#            console_font_3 = pygame.font.SysFont("Consolas", 18)

#            console_font_1 = pygame.font.Font("unifont-17.0.03.otf", 12)
#            console_font_2 = pygame.font.Font("unifont-17.0.03.otf", 22)
            console_font_3 = pygame.font.Font("unifont-17.0.03.otf", 20)
            console_font_4 = pygame.font.Font("unifont-17.0.03.otf", 28)

            #console_line_height = console_font.get_linesize()

            # Calculate how many lines can fit on the screen vertically
            #console_max_lines_on_screen = 350 // console_line_height

            console_surface_1 = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), flags=pygame.SRCALPHA)
            console_surface_1.set_colorkey((0, 0, 0))
            console_surface_mask = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), flags=pygame.SRCALPHA)
            console_surface_mask.blit(mask_image_3_shader_ui, (0, 0))

            # Two small surfaces sized to just the text regions (~3.7 MB total vs 19.8 MB)
            BOX_STDOUT_RECT = (1380, 40, 900, 200)   # x, y, w, h
            BOX_STREAM_RECT = (280, 260, 1100, 700)  # x, y, w, h
            console_box_stdout = pygame.Surface((BOX_STDOUT_RECT[2], BOX_STDOUT_RECT[3]), flags=pygame.SRCALPHA)
            console_box_stream = pygame.Surface((BOX_STREAM_RECT[2], BOX_STREAM_RECT[3]), flags=pygame.SRCALPHA)
            intro_cleared_once = False

        #______________________________________________________________________________________________________
        #___Pygame RENDER_TEXTURE______

        # 1. Create a blank off-screen surface the size of your window
        combined_surface = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), flags=pygame.SRCALPHA)

        #______________________________________________________________________________________________________
        #___ModernGL_INIT______________

        # Initialize ModernGL Context
        main_ctx = moderngl.create_context()

        print()
        print("Version Info")
        print("------------")
        print('ModernGL   :', moderngl.__version__)
        print('vendor     :', main_ctx.info['GL_VENDOR'])
        print('renderer   :', main_ctx.info['GL_RENDERER'])
        print('version    :', main_ctx.info['GL_VERSION'])
        print('Max Tex    :', main_ctx.info['GL_MAX_TEXTURE_IMAGE_UNITS'])
        print('Max Cbd Tex:', main_ctx.info['GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS'])
        print('code       :', main_ctx.version_code)
        print('python     :', sys.version)
        print('platform   :', sys.platform)
        print()

        # BEFORE THE LOOP: Create empty texture
        render_texture = main_ctx.texture((SCREEN_WIDTH, SCREEN_HEIGHT), 4)
        render_texture.swizzle = 'BGRA'

        if CONSOLE:
            console_texture_1 = main_ctx.texture((SCREEN_WIDTH, SCREEN_HEIGHT), 4)
            console_texture_1.swizzle = 'BGRA'
            console_texture_mask = main_ctx.texture((SCREEN_WIDTH, SCREEN_HEIGHT), 4)
            console_texture_mask.swizzle = 'BGRA'
        
        #___SOME_CONFIG_STUFF___
        cached_vars = config.load_paths_from_cache()
        random.shuffle(cached_vars["neural_indices_filenames_all"])
        neural_indices_filenames_all = cached_vars.get("neural_indices_filenames_all", [])
        video_filenames_all_vertical = cached_vars.get("video_filenames_all_vertical", [])

        log_accumulated_video_filenames_left = []
        log_accumulated_video_filenames_right = []

        #______________________________________________________________________________________________________
        #___DYNAMIC_VIDEO_DURATION/PLAYBACK_SPEED___
        # MAIN light_wave_tech.py
        # only needs to be done for the left side since the right side is identical
        video_durations = []
        video_playback_speeds = []  # <--- NEW: Keep track of the exact speeds!
        for fname in video_filenames_left:
            if "g_horizontal_static" in Path(fname).parts:
                video_duration = 6.0
                video_playback_speeds.append(1.0) # Default speed for static
            else:
                video_default_duration = 12.0
                #speed = random.uniform(2.0, 2.3)
                speed = random.uniform(1.8, 2.1)
                video_duration = video_default_duration / speed
                video_playback_speeds.append(speed) # Save the speed for this specific video
            video_durations.append(video_duration)

        #______________________________________________________________________________________________________
        #___LOAD CACHE_________________

        # --- SETUP THE SLIDING CACHE (QUEUE) ---
        MAX_CACHE_SIZE = 5
        video_stop_event = threading.Event()

        # Start the background loader thread
        video_queue_left = queue.Queue(maxsize=MAX_CACHE_SIZE)
        print(f"Starting background loader thread LEFT (Max cache: {MAX_CACHE_SIZE} videos)...")
        loader_thread_left = threading.Thread(
            target=video_loader_worker, 
            args=(video_filenames_left, video_queue_left, video_stop_event), 
            daemon=True
        )
        loader_thread_left.start()

        # Start the background loader thread
        video_queue_right = queue.Queue(maxsize=MAX_CACHE_SIZE)
        print(f"Starting background loader thread RIGHT (Max cache: {MAX_CACHE_SIZE} videos)...")
        loader_thread_right = threading.Thread(
            target=video_loader_worker, 
            args=(video_filenames_right, video_queue_right, video_stop_event), 
            daemon=True
        )
        loader_thread_right.start()

        random.shuffle(video_filenames_all_vertical)
        video_filenames_vertical_triune = video_filenames_all_vertical[:200]

        # Start the background loader thread
        video_queue_triune = queue.Queue(maxsize=MAX_CACHE_SIZE)
        print(f"Starting background loader thread TRIUNE (Max cache: {MAX_CACHE_SIZE} videos)...")
        loader_thread_triune = threading.Thread(
            target=video_loader_worker, 
            args=(video_filenames_vertical_triune, video_queue_triune, video_stop_event), 
            daemon=True
        )
        loader_thread_triune.start()

        #__________1st LEFT________________________________________

        # Get the very first video to start the player
        # (This will block for a fraction of a second until the thread loads the first clip)
        #video_left = video_queue_left.get()
        fname_left, video_left = video_queue_left.get()
        log_accumulated_video_filenames_left.append(fname_left)
        if video_left is None:
            print("Error loading initial video (LEFT).")
            return

        video_width_left, video_height_left = video_left.size

        #__________1st RIGHT_______________________________________

        #video_right = video_queue_right.get()
        fname_right, video_right = video_queue_right.get()
        log_accumulated_video_filenames_right.append(fname_right)
        if video_right is None:
            print("Error loading initial video (RIGHT).")
            return

        video_width_right, video_height_right = video_right.size

        #__________1st TRIUNE_______________________________________

        #video_vertical_triune_1 = video_queue_triune.get()
        fname_vertical_triune_1, video_vertical_triune_1 = video_queue_triune.get()
        log_accumulated_video_filenames_right.append(fname_vertical_triune_1)
        if video_vertical_triune_1 is None:
            print("Error loading initial video (TRIUNE_1).")
            return
        video_width_vertical_triune_1, video_height_vertical_triune_1 = video_vertical_triune_1.size

        """ # --- 2026-11-27: This is here (and has been) from 
            # the very beginning... not sure if its ever needed
        video_vertical_triune_2 = video_queue_triune.get()
        if video_vertical_triune_2 is None:
            print("Error loading initial video (TRIUNE_2).")
            return
        video_width_vertical_triune_2, video_height_vertical_triune_2 = video_vertical_triune_2.size

        video_vertical_triune_3 = video_queue_triune.get()
        if video_vertical_triune_3 is None:
            print("Error loading initial video (TRIUNE_3).")
            return
        video_width_vertical_triune_3, video_height_vertical_triune_3 = video_vertical_triune_3.size"""

        #______________________________________________________________________________________________________
        #___VARIOUS_VARS_______________

        screen_w, screen_h = screen.get_size()

        clock = pygame.time.Clock()
        running = True
        exit_signal = False
        total_frame_count = 0

        bass_hit_count  = 0
        snare_hit_count = 0
        hihat_hit_count = 0
        
        previous_amplitude_bass  = 0 
        previous_amplitude_snare = 0
        previous_amplitude_hihat = 0
        bass_snare_delta  = 0
        bass_hihat_delta  = 0
        snare_hihat_delta = 0

        current_time_left   = 0
        current_time_center = 0
        current_time_right  = 0

        matrix_code_video_base_folder = config.get("video_filepaths", {}).get("video_folder_matrix_code")
        matrix_code_videopath_left = f"{matrix_code_video_base_folder}/matrix_code_left_mask_960p.mp4"
        matrix_code_video_left = video_manager.FastVideoClip(matrix_code_videopath_left)
        matrix_code_video_left_width, matrix_code_video_left_height = matrix_code_video_left.size
        current_time_matrix_code_video_left = 0

        matrix_code_videopath_right = f"{matrix_code_video_base_folder}/matrix_code_right_mask_960p.mp4"
        matrix_code_video_right = video_manager.FastVideoClip(matrix_code_videopath_right)
        matrix_code_video_right_width, matrix_code_video_right_height = matrix_code_video_right.size
        current_time_matrix_code_video_right = 0

        left_horizontal_fullscreen = 0
        video_playback_counter_left  = 0
        video_playback_counter_right = 0
        random_inject_glitch_interval_left  = 4
        random_inject_glitch_interval_right = 4

        # --- Random text inits ---
        quantum_counts = np.load('DATA/quantum_json_batches/counts_data.npy')
        quantum_valid_indexes = np.nonzero(quantum_counts)[0]

        random_text_string_1 = random.choice(inspirational_words_combined).upper()
        random_text_string_2 = random.choice(inspirational_words_combined).upper()
        random_text_string_3 = random.choice(inspirational_words_combined).upper()
        render_text_flag = 0
        text_pos_flag = random.randint(1, 6)
        text_pos_offset_x = random.randint(300, 700)
        text_pos_offset_y = random.randint(200, 400)
        # ---

        last_matrix_code_timing = 0

        glitch_type_left  = "vertical"
        glitch_type_right = "vertical"

        fps_debug = []
        skipped_frames = 0

        #______________________________________________________________________________________________________
        #___LOAD_AUDIO_SYNC_DATA_______

        print("AUDIO: Loading data...")
        
        if ".mp3" in audio_path:
            audio_len = audio_manager.get_audio_len_mp3(audio_path)
        else:
            audio_len = audio_manager.get_audio_len(audio_path)

        print(f"audio_len: {audio_len}")
        audio_time_elapsed = 0
        audio_time_elapsed_rumble_xbox = 0
        audio_time_elapsed_rumble_hf8 = 0

        audio_base_filename = audio_path.replace("\\", "/")
        audio_base_filename = audio_base_filename.split("/")
        audio_base_filename = audio_base_filename[len(audio_base_filename)-1]
        audio_base_filename = audio_base_filename.split(".wav")
        audio_base_filename = audio_base_filename[0]
        print(f"audio_base_filename = {audio_base_filename}")

        # --- 2026-11-27: /DATA/audio_sync_data/analyze.py was used to find target_rms values across
        # ~950 songs (as a whole) and bass/snare/hihat separately; improves especially SUNO v5 sync
        # ---
        anim_data_bass_filepath  = f"{audio_sync_data_base_folder}/{audio_base_filename}_bass_keyframes.csv"
        if playlist_type == "CORE" or playlist_type == "SUMMER":
            anim_data_1 = audio_manager.load_animation_data(anim_data_bass_filepath, target_rms=0.33, clip_max=1.0)
        else:
            anim_data_1 = audio_manager.load_animation_data(anim_data_bass_filepath)
        anim_data_index_1 = 0
        anim_max_index_1 = len(anim_data_1) - 1

        anim_data_snare_filepath = f"{audio_sync_data_base_folder}/{audio_base_filename}_snare_keyframes.csv"
        if playlist_type == "CORE" or playlist_type == "SUMMER":
            anim_data_2 = audio_manager.load_animation_data(anim_data_snare_filepath, target_rms=0.43, clip_max=1.0)
        else:
            anim_data_2 = audio_manager.load_animation_data(anim_data_snare_filepath)
        anim_data_index_2 = 0
        anim_max_index_2 = len(anim_data_2) - 1

        anim_data_hihat_filepath = f"{audio_sync_data_base_folder}/{audio_base_filename}_hihat_keyframes.csv"
        if playlist_type == "CORE" or playlist_type == "SUMMER":
            anim_data_3 = audio_manager.load_animation_data(anim_data_hihat_filepath, target_rms=0.33, clip_max=1.0)
        else:
            anim_data_3 = audio_manager.load_animation_data(anim_data_hihat_filepath)
        anim_data_index_3 = 0
        anim_max_index_3 = len(anim_data_3) - 1

        # Separate index values for the rumble (vibrotactile)
        prev_amplitude_bass_rumble_xbox = prev_amplitude_snare_rumble_xbox = 0
        anim_data_index_1_rumble_xbox = anim_data_index_2_rumble_xbox = anim_data_index_3_rumble_xbox = 0
        anim_max_index_1_rumble_xbox = anim_max_index_1
        anim_max_index_2_rumble_xbox = anim_max_index_2
        anim_max_index_3_rumble_xbox = anim_max_index_3

        prev_amplitude_bass_rumble_hf8 = prev_amplitude_snare_rumble_hf8 = 0
        anim_data_index_1_rumble_hf8 = anim_data_index_2_rumble_hf8 = anim_data_index_3_rumble_hf8 = 0
        anim_max_index_1_rumble_hf8 = anim_max_index_1
        anim_max_index_2_rumble_hf8 = anim_max_index_2
        anim_max_index_3_rumble_hf8 = anim_max_index_3

        #______________________________
        #___INIT/LOAD MUSIC____________

        # Query the WASAPI host API directly for the default output device
        try:
            # Retrieve a tuple of all available host APIs
            all_hostapis = sd.query_hostapis()

            # Find the dictionary where 'WASAPI' is in the name
            wasapi_info = next((api for api in all_hostapis if 'WASAPI' in api['name']), None)

            # If we didn't find it, trigger the except block below
            if wasapi_info is None:
                raise ValueError("WASAPI is not available on this system.")

            wasapi_out_index = wasapi_info['default_output_device']
    
            # Get info on that specific device for your print statements
            device_info = sd.query_devices(wasapi_out_index)
            device_channels = device_info['max_output_channels']
    
            print(f"--- CURRENT PLAYBACK SETTINGS ---")
            print(f"Device Name : {device_info['name']}")
            print(f"Host API    : {wasapi_info['name']} ({wasapi_out_index})")
            print(f"Channels    : {device_channels}")
            print(f"Latency     : {device_info['default_low_output_latency']*1000:.1f} ms - {device_info['default_high_output_latency']*1000:.1f} ms")
            print(f"---------------------------------")

            sd.default.device = wasapi_out_index
            # ADJUST THIS BASED ON THE low_output_latency
            # AFTER POWER PLUG WAS OFF FROM THE MOTHERBOARD 2026-11-21
            # THIS NEEDED TO BE ADJUSTED TO 0.120 based on:
            #   Device Name : Headphones (Realtek USB Audio)
            #   Host API    : Windows WASAPI (20)
            #   Latency     : 3.0 ms - 10.0 ms
            # Analyzing Audio and Haptic Latency https://aistudio.google.com/prompts/1HvIJpT_ePCbvkq8NOJgp-7z-LLlWI8Rd

            sd.default.latency = 0.125

            #VR/Virtual Desktop
            #sd.default.latency = 0.127
    
        except ValueError:
            print("WASAPI is not available on this system.")

        needs_focus_click = not is_pygame_focused()
        focus_notice_text = (
            "WINDOW UNFOCUSED - CLICK SCREEN TO ENABLE +/- SONG RATING"
            if needs_focus_click else None
        )

        if device_channels > 2:
            #my_song_array, sample_rate, audio_len_seconds = ROG_Theta_71_SUNO_load_and_EQ(playlist_type, audio_path, bass_db=1.7, mid_db=1.7, treble_db=1.7)

            # 1. Start the heavy audio processing in the background
            executor = ProcessPoolExecutor(max_workers=1)
            audio_future = executor.submit(
                audio_manager.ROG_Theta_71_SUNO_load_and_EQ,
                playlist_type,
                audio_path,
                bass_db=1.7, 
                mid_db=1.7, 
                treble_db=1.7
            )

            # 2. Run the OpenGL loading screen on the MAIN thread until audio_future.done() is True
            should_continue = helper_functions.intro_countdown(
                main_ctx, SCREEN_WIDTH, SCREEN_HEIGHT, 
                is_done=audio_future.done,
                focus_warning=focus_notice_text,
                is_focused=is_pygame_focused   # Optional: lets the notice clear immediately if clicked
            )

            if not should_continue:
                # Terminate background worker immediately if user closed the window
                for proc in executor._processes.values():
                    proc.terminate()
                executor.shutdown(wait=False)
                pygame.quit()
                return

            # 3. Audio is already finished (or just finishing); grab the result.
            my_song_array, sample_rate, audio_len_seconds = audio_future.result()
            executor.shutdown(wait=True)
        else:
            #my_song_array, sample_rate, audio_len_seconds = SUNO_load_and_EQ(playlist_type, audio_path, bass_db=9.5, mid_db=0.0, treble_db=2.5)

            # JBL
            #my_song_array, sample_rate, audio_len_seconds = SUNO_load_and_EQ(playlist_type, audio_path, bass_db=9.5, mid_db=0.5, treble_db=2.7)

            # AKG
            #my_song_array, sample_rate, audio_len_seconds = SUNO_load_and_EQ(playlist_type, audio_path, bass_db=7.8, mid_db=1.8, treble_db=3.5)

            # 1. Start the heavy audio processing in the background
            executor = ProcessPoolExecutor(max_workers=1)
            audio_future = executor.submit(
                audio_manager.SUNO_load_and_EQ,
                playlist_type,
                audio_path,
                bass_db=7.8,
                mid_db=1.8,
                treble_db=3.5,
            )

            # 2. Run the OpenGL loading screen on the MAIN thread until audio_future.done() is True
            should_continue = helper_functions.intro_countdown(
                main_ctx, SCREEN_WIDTH, SCREEN_HEIGHT, 
                is_done=audio_future.done,
                focus_warning=focus_notice_text,
                is_focused=is_pygame_focused   # Optional: lets the notice clear immediately if clicked
            )

            if not should_continue:
                # Terminate background worker immediately if user closed the window
                for proc in executor._processes.values():
                    proc.terminate()
                executor.shutdown(wait=False)
                pygame.quit()
                return

            # 3. Audio is already finished (or just finishing); grab the result.
            my_song_array, sample_rate, audio_len_seconds = audio_future.result()
            executor.shutdown(wait=True)

            ## DIFFERENT APPROACH
            #my_song_array, sample_rate, audio_len_seconds = SUNO_load_and_EQ(playlist_type, audio_path, bass_db=0.0, mid_db=-6.0, treble_db=-4.3)

        inferred_channels = my_song_array.shape[1] if my_song_array.ndim > 1 else 1
        inferred_dtype = my_song_array.dtype.name
        print(f"Audio Sample Rate : {sample_rate} Hz (Requested)")
        print(f"Audio Channels    : {inferred_channels}")
        print(f"Audio Format      : {inferred_dtype}")

        #______________________________
        #___INTRO______________________

        random_intro_title = helper_functions.Get_Random_Intro_Title()
        print(f"random_intro_title: {random_intro_title}")
        #print(f"============DOODODODODODODODO: {len(console_stdout.get_buffer_contents())}")

        #______________________________
        #___SHADER_CACHE/MANAGER_______
        shader_cache = shader_manager.ShaderCache(main_ctx)
        
        if playlist_index >= 0:
            random_timeline = random.randint(0, 9)
            if random_timeline == 0:
                timeline_json_filepath = "DATA/timelines/timeline_cyan_intro_v1.json"
                console_color_intro = CYAN_LIGHT
            elif random_timeline == 1:
                timeline_json_filepath = "DATA/timelines/timeline_cyan_intro_v2.json"
                console_color_intro = CYAN_LIGHT
            elif random_timeline == 2:
                timeline_json_filepath = "DATA/timelines/timeline_magenta_intro_v1.json"
                console_color_intro = MAGENTA_LIGHT
            elif random_timeline == 3:
                timeline_json_filepath = "DATA/timelines/timeline_rainbow_1_intro_v1.json"
                console_color_intro = MAGENTA_LIGHT
            elif random_timeline == 4:
                timeline_json_filepath = "DATA/timelines/timeline_rainbow_2_intro_v1.json"
                console_color_intro = MAGENTA_LIGHT
            elif random_timeline == 5:
                timeline_json_filepath = "DATA/timelines/timeline_rainbow_3_intro_v1.json"
                console_color_intro = MAGENTA_LIGHT
            elif random_timeline == 6:
                timeline_json_filepath = "DATA/timelines/timeline_magenta_intro_v2.json"
                console_color_intro = MAGENTA_LIGHT
            elif random_timeline == 7:
                timeline_json_filepath = "DATA/timelines/timeline_rainbow_1_intro_v2.json"
                console_color_intro = MAGENTA_LIGHT
            elif random_timeline == 8:
                timeline_json_filepath = "DATA/timelines/timeline_rainbow_2_intro_v2.json"
                console_color_intro = MAGENTA_LIGHT
            elif random_timeline == 9:
                timeline_json_filepath = "DATA/timelines/timeline_rainbow_3_intro_v2.json"
                console_color_intro = MAGENTA_LIGHT
        else:
            timeline_json_filepath = "DATA/timelines/v2_timeline_glitch_prod.json"
            console_color_intro = CYAN_LIGHT

        #timeline_json_filepath = "DATA/timelines/timeline_rainbow_1_intro.json"
        #console_color_intro = MAGENTA_LIGHT

        #console_color_intro = MAGENTA_LIGHT
        #timeline_json_filepath = "DATA/timelines/timeline_test.json"
        #timeline_json_filepath = "DATA/timelines/timeline_cyan_intro.json"
        #timeline_json_filepath = "DATA/timelines/timeline_magenta_intro.json"
        #timeline_json_filepath = "DATA/timelines/timeline_rainbow_2_intro.json"


        timeline_manager = shader_manager.ShaderTimelineManager(
            DEBUG,
            config_shader_path_glsl,
            main_ctx,
            SCREEN_WIDTH,
            SCREEN_HEIGHT,
            audio_path,
            timeline_json_filepath,
            neural_indices_filenames_all,
            True,
            shader_cache,
            video_playback_speeds,
            video_durations
        )

# USE THIS TO DEBUG
        """timeline_manager = shader_manager.ShaderTimelineManager(
            DEBUG,
            config_shader_path_glsl,
            main_ctx,
            SCREEN_WIDTH,
            SCREEN_HEIGHT,
            audio_path,
            "DEBUG/debug_resolved_timeline_90735696-7cdb-4249-aa5c-c1da87702fce.json",
            neural_indices_filenames_all,
            False,
            shader_cache,
            video_playback_speeds,
            video_durations
        )"""


        song_rating_manager = audio_manager.SongRatingManager()

        #______________________________________________________________________________________________________
        #___MAIN_LOOP__________________

        executor = ThreadPoolExecutor(max_workers=4)

        #______________________________
        #___START MUSIC________________

        # Play the audio; this directly interfaces with WASAPI/DirectSound
        if inferred_channels > 2:
            AV_SYNC_OFFSET = 0.015 # 2026-11-22: THIS IS GOOD (TESTED WITH VIBRATION)
            master_clock = audio_manager.AudioMasterClock(my_song_array, sample_rate)
            stream = sd.OutputStream(
                samplerate=sample_rate, 
                channels=8, 
                callback=master_clock.callback, 
                latency=0.125
            )
        else:
            #AV_SYNC_OFFSET = 0.015 # 2026-11-23: THIS IS GOOD (TESTED WITHOUT VIBRATION)
            AV_SYNC_OFFSET = 0.019 # 2026-12-01: THIS IS GOOD (TESTED WITHOUT VIBRATION)
            master_clock = audio_manager.AudioMasterClock(my_song_array, sample_rate)
            stream = sd.OutputStream(
                samplerate=sample_rate, 
                channels=2, 
                callback=master_clock.callback, 
                latency=0.125
            )

        # --- log start ---
        hardware_latency = stream.latency
        fine_tune_offset = 0.000 
        total_av_offset = hardware_latency - fine_tune_offset
        log_AV_SYNC_OFFSET = -total_av_offset
        print(f":::::: {log_AV_SYNC_OFFSET}")
        log_file = "LOG_SD_LATENCY.txt"
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"{log_AV_SYNC_OFFSET}\n")
        # --- log end ---

        console_mask_uploaded = False
        console_mask_outro_uploaded = False

        # perf_time is used to advance video frames
        start_time = time.perf_counter()
        last_loop_time = start_time
        current_pygame_time = 0.0

        force_focus_pygame()
        with stream:
            while running:

                total_frame_count += 1

                # (total_frame_count - 1) % N == 0 guarantees Frame 1 is always drawn/uploaded,
                # then evenly skips every N-1 frames afterward
                update_console_this_frame = ((total_frame_count - 1) % CONSOLE_UPDATE_INTERVAL == 0)

                # --- CALCULATE DELTA TIME ---
                current_perf_time = time.perf_counter()
                dt = current_perf_time - last_loop_time
                last_loop_time = current_perf_time

                # --- Use the tracked time for sync ---
                # Calculate time in seconds for timeline_manager
                master_clock_cycle = master_clock.get_dac_time(stream)
                if master_clock_cycle < 0.0: master_clock_cycle = 0.0
                current_pygame_time = master_clock_cycle
            
                # Calculate time in milliseconds for audio sync
#                audio_time_elapsed = int((master_clock_cycle - AV_SYNC_OFFSET) * 1000)
#                audio_time_elapsed_rumble_xbox = int((master_clock_cycle + 0.025) * 1000)
#                audio_time_elapsed_rumble_hf8  = int((master_clock_cycle + 0.015) * 1000)

                audio_time_elapsed = int((master_clock_cycle - AV_SYNC_OFFSET) * 1000)
                audio_time_elapsed_rumble_xbox = int((master_clock_cycle + 0.029) * 1000)
#                audio_time_elapsed_rumble_hf8  = int((master_clock_cycle + 0.019) * 1000)
                audio_time_elapsed_rumble_hf8  = int((master_clock_cycle + 0.015) * 1000)


                # --- FIX: REMOVE PER-FRAME RANDOMIZATION ---
                # video_playback_speed = random.uniform(1.9, 2.5) 

                # --- USE THE PRE-CALCULATED SPEED FOR THIS EXACT VIDEO ---
                if video_playback_counter_left < len(video_playback_speeds):
                    video_playback_speed = video_playback_speeds[video_playback_counter_left]
                else:
                    video_playback_speed = 2.2 # Fallback
                #print(f"______________ {video_playback_speed} _______")
                
                # 1. a dictionary to map futures to Unique Video IDs
                futures_map = {}

                # Matrix effect videos L/R
                futures_matrix = []
                futures_resize_np_arr = []

                # ADD outro time +2500
                if audio_time_elapsed >= (audio_len*1000)+2500:
                    running = False

                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                    elif event.type == pygame.KEYDOWN:
                        # ESC just stops the current song (moves to the next one)
                        if event.key == pygame.K_ESCAPE:
                            running = False

                        # 'x' stops the current song AND sends the kill signal
                        if event.key == pygame.K_x:
                            exit_signal = True
                            running = False 

                        if event.key == pygame.K_KP_PLUS:
                            song_rating_manager.change_song_rating(audio_path, 1)

                        if event.key == pygame.K_KP_MINUS:
                            song_rating_manager.change_song_rating(audio_path, -1)

                        # KEYPAD ETC. MAPPINGS 2026-08-16: 
                        # https://aistudio.google.com/app/prompts/1ctO3OYDyyioOv57ClTba9fmYKR2zIX_v
                        #if event.key == pygame.K_KP1:
                        #if event.key == pygame.K_KP2:
 
                if running:

                    if total_frame_count % 55 == 0:
                        random_code_seq = helper_functions.get_random_code_sequence()
                        print(f"{random_code_seq}")
                    if total_frame_count % 105 == 0: 
                        random_poem_seq = helper_functions.get_random_poem_sequence()
                        print(f"{random_poem_seq}")

                    #______________________________________________________________________________________________________
                    #___AUDIO_SYNC_________
                    # 1. Determine the glitch/zoom effect ONCE for the entire frame

                    apply_glitch_1 = apply_glitch_2 = apply_glitch_3 = False
                    apply_flash_1 = apply_flash_2 = apply_flash_3 = False

                    #______________________
                    # Create a temporary variable to hold the highest spike we find this frame
                    highest_bass_this_frame  = 0.0
                    highest_snare_this_frame = 0.0
                    highest_hihat_this_frame = 0.0

                    # Fast-forward our CSV data index to match the song's current time
                    # This ensures the visuals stay perfectly in sync even if the frame rate drops
                    #___BASS_______________
                    while anim_data_index_1 < anim_max_index_1 and anim_data_1[anim_data_index_1 + 1][0] < audio_time_elapsed:
                        anim_data_index_1 += 1
                        skipped_frames += 1

                        # Check if this skipped frame had a high amplitude
                        if anim_data_1[anim_data_index_1][1] > highest_bass_this_frame:
                            highest_bass_this_frame = anim_data_1[anim_data_index_1][1]

                    # Now, current_amplitude_bass will never "miss" a spike between visual frames!
                    current_amplitude_bass = highest_bass_this_frame

                    if current_amplitude_bass >= THRESHOLD_BASS:
                        bass_amplitude_delta = round(current_amplitude_bass - previous_amplitude_bass, 4)
                        previous_amplitude_bass = current_amplitude_bass
                    else:
                        bass_amplitude_delta = 0

                    #___SNARE______________
                    while anim_data_index_2 < anim_max_index_2 and anim_data_2[anim_data_index_2 + 1][0] < audio_time_elapsed:
                        anim_data_index_2 += 1
                        if anim_data_2[anim_data_index_2][1] > highest_snare_this_frame:
                            highest_snare_this_frame = anim_data_2[anim_data_index_2][1]
                    current_amplitude_snare = highest_snare_this_frame

                    if current_amplitude_snare >= THRESHOLD_SNARE:
                        snare_amplitude_delta = round(current_amplitude_snare - previous_amplitude_snare, 4)
                        previous_amplitude_snare = current_amplitude_snare
                    else:
                        snare_amplitude_delta = 0

                    #___HIHAT______________
                    while anim_data_index_3 < anim_max_index_3 and anim_data_3[anim_data_index_3 + 1][0] < audio_time_elapsed:
                        anim_data_index_3 += 1
                        if anim_data_3[anim_data_index_3][1] > highest_hihat_this_frame:
                            highest_hihat_this_frame = anim_data_3[anim_data_index_3][1]
                    current_amplitude_hihat = highest_hihat_this_frame

                    if current_amplitude_hihat >= THRESHOLD_HIHAT:
                        hihat_amplitude_delta = round(current_amplitude_hihat - previous_amplitude_hihat, 4)
                        previous_amplitude_hihat = current_amplitude_hihat
                    else:
                        hihat_amplitude_delta = 0

                    bass_snare_delta  = abs(bass_amplitude_delta - snare_amplitude_delta)
                    bass_hihat_delta  = abs(bass_amplitude_delta - hihat_amplitude_delta)
                    snare_hihat_delta = abs(snare_amplitude_delta - hihat_amplitude_delta)

                    # Pre-scale amplitudes matching your original logic
                    # Pack them into tuples representing vec3 in GLSL
                    audio_amp_top = (
                        current_amplitude_bass * 60.0,
                        current_amplitude_snare * 60.0,
                        current_amplitude_hihat * 60.0
                    )
    
                    audio_amp_bottom = (
                        current_amplitude_bass * 35.0, 
                        current_amplitude_snare * 35.0, 
                        current_amplitude_hihat * 35.0
                    )

                    #____________________________
                    # --- (Threshold Trigger) ---

                    zoom_amount = 0

                    # MEDIUM
                    zoom_intensity_1 = 15
                    zoom_intensity_2 = 20
                    zoom_intensity_3 = 25

                    #print(f"______________________ {bass_amplitude_delta}")

                    if current_amplitude_bass >= THRESHOLD_BASS:

                        apply_glitch_1 = True

                        if current_amplitude_bass >= 0.8:
                            if DEBUG: print(f"curr_amp_bass: {current_amplitude_bass:.4f}")

                        #___ZOOM_IN________
                        if current_amplitude_bass >= THRESHOLD_BASS_POSITIVE:
                            if random.randint(0, 1) == 0 and (total_frame_count % 10 == 0):
                                #zoom_intensity_to_apply = zoom_intensity_1
                                zoom_intensity_to_apply = zoom_intensity_2
                            else:
                                #zoom_intensity_to_apply = zoom_intensity_2
                                zoom_intensity_to_apply = zoom_intensity_3

                            if current_amplitude_bass >= 0.55:
                                zoom_amount = min(zoom_intensity_to_apply, zoom_intensity_to_apply * (current_amplitude_bass*2))
                            elif current_amplitude_bass >= 0.75:
                                zoom_amount = min(zoom_intensity_to_apply, zoom_intensity_to_apply * (current_amplitude_bass*2))
                            else:
                                zoom_amount = min(zoom_intensity_to_apply, zoom_intensity_to_apply * (current_amplitude_bass*3))
                        elif current_amplitude_bass >= THRESHOLD_BASS_NEGATIVE:
                        #___ZOOM_OUT_______
                            if random.randint(0, 1) == 0 and (total_frame_count % 10 == 0):
                                #zoom_intensity_to_apply = zoom_intensity_2
                                zoom_intensity_to_apply = zoom_intensity_1
                            else:
                                #zoom_intensity_to_apply = zoom_intensity_3
                                zoom_intensity_to_apply = zoom_intensity_2
                            zoom_amount = max(-zoom_intensity_to_apply, -zoom_intensity_to_apply * (current_amplitude_bass*3))

                    if current_amplitude_snare >= THRESHOLD_SNARE and bass_snare_delta >= 0.05:
                        apply_glitch_2 = True

                    if current_amplitude_snare >= THRESHOLD_SNARE and \
                       bass_snare_delta >= 0.08 and bass_hihat_delta >= 0.08 and snare_hihat_delta >= 0.08:

                        if current_amplitude_snare >= 0.8:
                            if DEBUG: print(f"curr_amp_snare: {current_amplitude_snare:.4f}")

                        #___ZOOM_IN________
                        if random.randint(0, 1) == 0 and (total_frame_count % 10 == 0):
                            if current_amplitude_snare >= 0.65:
                                zoom_amount = min(zoom_intensity_2, zoom_intensity_2 * (current_amplitude_snare*2))
                            elif current_amplitude_snare >= 0.75:
                                zoom_amount = min(zoom_intensity_2, zoom_intensity_2 * (current_amplitude_snare*1.5))
                            else:
                                zoom_amount = min(zoom_intensity_2, zoom_intensity_2 * (current_amplitude_snare*2.5))
                        else:
                        #___ZOOM_OUT_______
                            if current_amplitude_snare >= 0.65:
                                zoom_amount = max(-zoom_intensity_2, -zoom_intensity_2 * (current_amplitude_snare*2))
                            elif current_amplitude_snare >= 0.75:
                                zoom_amount = max(-zoom_intensity_2, -zoom_intensity_2 * (current_amplitude_snare*1.5))
                            else:
                                zoom_amount = max(-zoom_intensity_2, -zoom_intensity_2 * (current_amplitude_snare*2.5))

                    if current_amplitude_hihat >= THRESHOLD_HIHAT:
                        apply_glitch_3 = True

                        if current_amplitude_hihat >= 0.8:
                            if DEBUG: print(f"curr_amp_hihat: {current_amplitude_hihat:.4f}")

                    #______________________________________________________________________________________________________
                    # ___COMPUTE THE FLASH EFFECT INTENSITY___

                    current_amplitude_bass_positive_max = 0
                    current_amplitude_snare_positive_max = 0

                    if current_amplitude_bass >= (THRESHOLD_BASS-0.10) and bass_amplitude_delta >= 0.010:

                        if current_amplitude_bass >= 0.8:
                            if DEBUG: print(f"  BASS_STATE_1: {current_amplitude_bass:.4f}")
                            if bass_amplitude_delta < 0.1:
                                if DEBUG: print(f"  >>>> bass_delta: {bass_amplitude_delta:.4f}\n   prev {previous_amplitude_bass:.4f}\n   curr: {current_amplitude_bass:.4f}")

                            current_amplitude_bass_positive_max = 1
                            apply_flash_1 = True

                            """if current_amplitude_bass >= 0.85:
                                if random.randint(0, 2) == 2:
                                    apply_flash_1 = True
                            else:
                                apply_flash_1 = True"""
                        else:
                            if current_amplitude_bass >= THRESHOLD_BASS_POSITIVE:                                    
                                if DEBUG: print(f"  BASS_STATE_2: {current_amplitude_bass:.4f}")
                                if bass_amplitude_delta < 0.1:
                                    if DEBUG: print(f"  >>>> bass_delta: {bass_amplitude_delta:.4f}\n   prev {previous_amplitude_bass:.4f}\n   curr: {current_amplitude_bass:.4f}")

                                apply_flash_1 = True

                    if current_amplitude_snare >= THRESHOLD_SNARE and \
                       snare_amplitude_delta >= 0.035 and \
                       bass_snare_delta > 0.035: # and bass_hihat_delta > 0.065:

                        snare_hit_count += 1

                        if current_amplitude_bass_positive_max == 0:
                            if current_amplitude_snare >= 0.8:
                                if DEBUG: print(f"  SNARE_STATE_1: {current_amplitude_snare:.4f}")
                                if DEBUG: print(f"  BASS_SNARE_DELTA: {bass_snare_delta:.4f}")
                                if snare_amplitude_delta < 0.1:
                                    if DEBUG: print(f"  >>>> snare_delta: {snare_amplitude_delta:.4f}\n   prev {previous_amplitude_snare:.4f}\n   curr: {current_amplitude_snare:.4f}")

                                current_amplitude_snare_positive_max = 1
                                apply_flash_2 = True
                                
                                """if current_amplitude_snare >= 0.85:
                                    if random.randint(0, 3) == 3:
                                        apply_flash_2 = True
                                else:
                                    apply_flash_2 = True"""
                            else:
                                if bass_snare_delta > 0.065 and bass_hihat_delta > 0.065:
                                    if DEBUG: print(f"  SNARE_STATE_2: {current_amplitude_snare:.4f}")
                                    if DEBUG: print(f"  BASS_SNARE_DELTA: {bass_snare_delta:.4f}")
                                    if snare_amplitude_delta < 0.1:
                                        if DEBUG: print(f"  >>>> snare_delta: {snare_amplitude_delta:.4f}\n   prev {previous_amplitude_snare:.4f}\n   curr: {current_amplitude_snare:.4f}")

                                    apply_flash_2 = True

                    if current_amplitude_hihat >= THRESHOLD_HIHAT and \
                       hihat_amplitude_delta >= 0.040: # and \
                       #snare_hihat_delta > 0.070 and bass_hihat_delta > 0.070:

                        hihat_hit_count += 1

                        if DEBUG: print(f"HIHAT_STATE_1: {current_amplitude_hihat:.4f}")
                        if DEBUG: print(f"  BASS_HIHAT_DELTA: {bass_hihat_delta:.4f}")
                        if DEBUG: print(f"  SNARE_HIHAT_DELTA: {snare_hihat_delta:.4f}")
                        if hihat_amplitude_delta < 0.1:
                            if DEBUG: print(f"  >>>> hihat_delta: {hihat_amplitude_delta:.4f}\n   prev {previous_amplitude_hihat:.4f}\n   curr: {current_amplitude_hihat:.4f}")

                        apply_flash_3 = True

                    #______________________________________________________________________________________________________
                    #___FRAME_RENDER_______

                    current_time_random_var = random.uniform(0, 1)

                    # --- Only launch video playback when main_sequence_event requires it (render_texture)
                    if timeline_manager.is_main_sequence_event(current_pygame_time):
                        if current_time_left < video_left.duration:

                            nth_frame = 4 if video_width_left == 2560 else 5
                            # 1. Is this video interval scheduled to have the glitch effect?
                            is_glitch_video = (video_playback_counter_left % random_inject_glitch_interval_left == 0)
     
                            # 2. Limit the glitch application to every nth frame (1/nth of the time)
                            if is_glitch_video and (total_frame_count % nth_frame == 0):
                                inject_glitch = 1
                            else:
                                inject_glitch = 0

                            if video_width_left == 2560 and (total_frame_count % nth_frame == 0): inject_glitch = 1
       
                            # Define our target sizes to make the code cleaner
                            target_sizes = (2560, 1504, 1510, 1376, 1280)

                            if (video_width_left == 2560) or \
                               (video_width_left == 2560 and video_width_right == 1504) or \
                               (video_width_left == 2560 and video_width_right == 1510) or \
                               (video_width_left == 2560 and video_width_right == 1376) or \
                               (video_width_left == 2560 and video_width_right == 1280):

                                f1 = executor.submit(video_manager.process_video_unified, video_left, current_time_left, \
                                                     actual_width, actual_height, "left_square", video_right.size[0], \
                                                     None, inject_glitch, glitch_type_left, safe_glitch_left)
                                futures_map[f1] = "left_square"

                            elif (video_width_left == 1510 and video_width_right == 1510) or \
                                 (video_width_left == 1504 and video_width_right == 1504) or \
                                 (video_width_left == 1376 and video_width_right == 1376) or \
                                 (video_width_left == 1280 and video_width_right == 1280) or \
                                 (video_width_left == 1510 and video_width_right == 1504) or \
                                 (video_width_left == 1504 and video_width_right == 1510) or \
                                 (video_width_left == 1376 and video_width_right == 1280) or \
                                 (video_width_left == 1280 and video_width_right == 1376) or \
                                 (video_width_left == 1376 and video_width_right == 1504) or \
                                 (video_width_left == 1504 and video_width_right == 1376) or \
                                 (video_width_left == 1376 and video_width_right == 1510) or \
                                 (video_width_left == 1510 and video_width_right == 1376) or \
                                 (video_width_left == 1280 and video_width_right == 1504) or \
                                 (video_width_left == 1504 and video_width_right == 1280) or \
                                 (video_width_left == 1280 and video_width_right == 1510) or \
                                 (video_width_left == 1510 and video_width_right == 1280):

                                f1 = executor.submit(video_manager.process_video_unified, video_left, current_time_left, \
                                                     actual_width, actual_height, "left_square", video_right.size[0], \
                                                     None, inject_glitch, glitch_type_left, safe_glitch_left)
                                futures_map[f1] = "left_square"

                            elif video_width_right not in target_sizes:
                                # Right is NOT 1504 and NOT 1280 -> Render Left

                                f1 = executor.submit(video_manager.process_video_unified, video_left, current_time_left, \
                                                     actual_width, actual_height, "left_square", video_right.size[0], \
                                                     None, inject_glitch, glitch_type_left, safe_glitch_left)
                                futures_map[f1] = "left_square"

                            #left_horizontal_fullscreen = 1 if video_width_left in target_sizes else 0
                            left_horizontal_fullscreen = 1 if video_width_left in (1504, 1510, 1376, 1280, 2560) else 0

                            # Half the speed for static fullscreen img video
                            if video_width_left == 2560:
                                #current_time_left += dt/2.25
                                current_time_left += dt
                            else:
                                # Advance timeline naturally by real elapsed time (1.0x native speed)
                                #current_time_left += dt * 2.25
                                #current_time_left += dt * video_playback_speed

                                if timeline_manager.is_special_fx_pause(current_pygame_time):
                                    current_time_left += dt/2.0
                                else:
                                    current_time_left += dt * video_playback_speed
                        else:
                            video_playback_counter_left += 1

                            random_inject_glitch_interval_left = random.randint(4, 8)
                            if random.randint(0, 1) == 1:
                                glitch_type_left = "horizontal"
                            else:
                                glitch_type_left = "vertical"

                            tmp_random_words = []
                            for i in range(len(inspirational_words_combined)-1):
                                drawn_quantum_index = np.random.choice(quantum_valid_indexes)
                                drawn_quantum_count = quantum_counts[drawn_quantum_index]

                                if drawn_quantum_count > 8:
                                    tmp_random_words.append(inspirational_words_combined[i])

                            random_text_string_1 = random.choice(tmp_random_words).upper()
                            random_text_string_2 = random.choice(tmp_random_words).upper()
                            random_text_string_3 = random.choice(tmp_random_words).upper()

                            text_pos_flag = random.randint(1, 6)
                            text_pos_offset_x = random.randint(300, 600)
                            text_pos_offset_y = random.randint(200, 400)

                            if random.randint(0, 2) == 2:
                                render_text_flag = 1
                            else:
                                render_text_flag = 0

                            video_manager.safe_close_clip(video_left)
                            current_time_left = 0
                            left_horizontal_fullscreen = 0

                            # 1. Get the NEXT video from the preloaded queue!
                            # If queue is empty (because player caught up), this briefly blocks.
                            # As soon as we get it, the Queue size drops, waking up the background thread.
                            #video_left = video_queue_left.get()
                            fname_left, video_left = video_queue_left.get()
                            log_accumulated_video_filenames_left.append(fname_left)
                    
                            # 2. Check for the end of the playlist
                            if video_left is None:
                                print("Reached end of playlist.")
                                running = False
                                break

                            video_width_left, video_height_left = video_left.size
                            #print(f"Video width_left: {video_width_left}")
                            #print(f"Video height_left: {video_height_left}")

                            left_horizontal_fullscreen = 1 if video_width_left in (1504, 1510, 1376, 1280, 2560) else 0

                                                                     # -- THIS FOR THE SEGMENTS ENSURE SYNC
                        if current_time_right < video_right.duration and current_time_left < video_left.duration:
                            if left_horizontal_fullscreen == 0: # Only queue right side if left isn't fullscreen

                                is_glitch_video_right = (video_playback_counter_right % random_inject_glitch_interval_right == 0)

                                # 2. Limit the glitch application to every nth frame (1/nth of the time)
                                if is_glitch_video_right and (total_frame_count % 5 == 0):
                                    inject_glitch = 1
                                else:
                                    inject_glitch = 0

                                if (video_width_left == 1120 or video_width_left == 1122) and video_width_right == 832:

                                    f1 = executor.submit(video_manager.process_video_unified, video_right, current_time_right, \
                                                         actual_width, actual_height, "vertical_triune", None, \
                                                         22, inject_glitch, glitch_type_right, safe_glitch_triune)
                                    futures_map[f1] = "triune_right_22" # Assign unique ID

                                    f2 = executor.submit(video_manager.process_video_unified, video_vertical_triune_1, current_time_right, \
                                                         actual_width, actual_height, "vertical_triune", None, \
                                                         33, inject_glitch, glitch_type_right, safe_glitch_triune)
                                    futures_map[f2] = "triune_vert_33"

                                elif (video_width_left == 1120 or video_width_left == 1122) and video_width_right == 928:
 
                                    f1 = executor.submit(video_manager.process_video_unified, video_right, current_time_right, \
                                                         actual_width, actual_height, "vertical_triune", None, \
                                                         44, inject_glitch, glitch_type_right)
                                    futures_map[f1] = "triune_right_44"

                                    f2 = executor.submit(video_manager.process_video_unified, video_vertical_triune_1, current_time_right, \
                                                         actual_width, actual_height, "vertical_triune", None, \
                                                         55, inject_glitch, glitch_type_right, safe_glitch_triune)
                                    futures_map[f2] = "triune_vert_55"

                                elif (video_width_left == 1120 or video_width_left == 1122) and video_width_right == 960:
 
                                    f1 = executor.submit(video_manager.process_video_unified, video_right, current_time_right, \
                                                         actual_width, actual_height, "vertical_triune", None, \
                                                         66, inject_glitch, glitch_type_right)
                                    futures_map[f1] = "triune_right_66"

                                    f2 = executor.submit(video_manager.process_video_unified, video_vertical_triune_1, current_time_right, \
                                                         actual_width, actual_height, "vertical_triune", None, \
                                                         77, inject_glitch, glitch_type_right, safe_glitch_triune)
                                    futures_map[f2] = "triune_vert_77"

                                else:
                                    f1 = executor.submit(video_manager.process_video_unified, video_right, current_time_right, \
                                                         actual_width, actual_height, "right_square", video_left.size[0], None, \
                                                         inject_glitch, glitch_type_right, safe_glitch_right)
                                    futures_map[f1] = "right_square"

                            # Advance timeline naturally by real elapsed time

                            if timeline_manager.is_special_fx_pause(current_pygame_time):
                                current_time_right += dt/2.0
                            else:
                                current_time_right += dt * video_playback_speed
                        else:
                            left_horizontal_fullscreen = 1 if video_width_left in (1504, 1510, 1376, 1280, 2560) else 0
                            video_playback_counter_right += 1

                            random_inject_glitch_interval_right = random.randint(4, 8)
                            if random.randint(0, 1) == 1:
                                glitch_type_right = "horizontal"
                            else:
                                glitch_type_right = "vertical"

                            video_manager.safe_close_clip(video_right)
                            video_manager.safe_close_clip(video_vertical_triune_1)
                            current_time_right = 0

                            # 1. Get the NEXT video from the preloaded queue!
                            # If queue is empty (because player caught up), this briefly blocks.
                            # As soon as we get it, the Queue size drops, waking up the background thread.
                            #video_right = video_queue_right.get()
                            fname_right, video_right = video_queue_right.get()
                            log_accumulated_video_filenames_right.append(fname_right)
                    
                            # 2. Check for the end of the playlist
                            if video_right is None:
                                print("Reached end of playlist.")
                                running = False
                                break
                            video_width_right, video_height_right = video_right.size

                            #print(f"Video width_right: {video_width_right}")
                            #print(f"Video height_right: {video_height_right}")

                            # LEFT SITUATION NEVER HAPPENS BECAUSE THERE IS NOT VERTICAL FORMAT IN LEFT
                            if video_width_left == 832 or video_width_left == 928 or video_width_left == 960 or \
                               video_width_right == 832 or video_width_right == 928 or video_width_right == 960:

                                #video_vertical_triune_1 = video_queue_triune.get()
                                fname_vertical_triune_1, video_vertical_triune_1 = video_queue_triune.get()
                                log_accumulated_video_filenames_right.append(fname_vertical_triune_1)
                                if video_vertical_triune_1 is None:
                                    print("Reached end of playlist.")
                                    running = False
                                    break
                                video_width_vertical_triune_1, video_height_vertical_triune_1 = video_vertical_triune_1.size

                    #______________________________________________________________________________________________________
                    #___HARVEST RESULTS AND DRAW THE FRAMES___

                    combined_surface.fill(BLACK)
                    if CONSOLE and update_console_this_frame: 
                        console_surface_1.fill(BLACK)

                    if current_time_matrix_code_video_left < matrix_code_video_left.duration:
                        futures_matrix.append(executor.submit(video_manager.process_matrix_video, matrix_code_video_left, \
                                                              current_time_matrix_code_video_left, (0, 0)))
                        current_time_matrix_code_video_left += dt
                    else:
                        current_time_matrix_code_video_left = 0

                    if current_time_matrix_code_video_right < matrix_code_video_right.duration:
                        futures_matrix.append(executor.submit(video_manager.process_matrix_video, matrix_code_video_right, \
                                                              current_time_matrix_code_video_right, (3190, 0)))
                        current_time_matrix_code_video_right += dt
                    else:
                        current_time_matrix_code_video_right = 0

                    for future_matrix in as_completed(futures_matrix):
                        try:
                            matrix_np, position = future_matrix.result()
                            matrix_surface = pygame.surfarray.make_surface(matrix_np)
                            combined_surface.blit(matrix_surface, position)
                        except Exception as e:
                            print(f"Error in rendering thread: {e}")

                    # 2. Iterate over the dictionary keys and assemble the pieces
                    for future in as_completed(futures_map.keys()):
                        try:
                            # Get the unique ID we assigned to this future
                            vid_id = futures_map[future]

                            frame_np, position, dimensions = future.result()
                            target_width, target_height = dimensions

                            # 3. USE VID_ID INSTEAD OF POSITION FOR CACHING!
                            # Defensive check: Also ensure the shape matches in case a glitch dynamically resizes a video
                            if vid_id not in resize_frame_arr_buffer_cache or \
                               resize_frame_arr_buffer_cache[vid_id].shape != (target_width, target_height, 3):
                                # Allocate dedicated buffer for THIS specific video
                                resize_frame_arr_buffer_cache[vid_id] = np.empty((target_width, target_height, 3), dtype=np.uint8)
        
                            # 4. Grab the recycled buffer using our unique Video ID
                            recycled_buffer = resize_frame_arr_buffer_cache[vid_id]

                            futures_resize_np_arr.append(
                                executor.submit(video_manager.resize_frame_arr, frame_np, position, dimensions, recycled_buffer)
                            )
                        
                        except Exception as e:
                            print(f"Error in rendering thread: {e}")

                    for fut in as_completed(futures_resize_np_arr):
                        try:
                            resized_frame_np, position, dimensions = fut.result()
                            surface = pygame.surfarray.make_surface(resized_frame_np)

                            if video_width_left == 2560:
                                tmp_pos_x, tmp_pos_y = position
                                tmp_width, tmp_height = dimensions

                                tmp_surface = surface
                                if current_time_left >= int(video_left.duration/2.25):
                                    tmp_surface = pygame.transform.rotate(tmp_surface, -1)
                                    tmp_pos_y = tmp_pos_y-30

                                if current_time_left >= int(video_left.duration/1.5):
                                    tmp_surface = pygame.transform.rotate(tmp_surface, 1)
                                    tmp_surface = pygame.transform.flip(tmp_surface, True, False)
                                    tmp_pos_y = tmp_pos_y-30

                                if surface is not None:
                                    combined_surface.blit(tmp_surface, (tmp_pos_x, tmp_pos_y))
                            else:
                                if surface is not None:
                                    # Blit the un-altered puzzle piece onto our combined canvas
                                    combined_surface.blit(surface, position)
                        except Exception as e:
                            print(f"Error in resize_frame_np thread: {e}")

                    #______________________________________________________________________________________________________
                    # ___SURFACE_MANIPULATIONS___

                    #___APPLY_UI_MASK______
                    combined_surface.blit(mask_image_1, (0, 0))
####### >>> REMOVE THIS IF MOVING TO CONSOLE TYPE OF THING ^^^^^^
##      >>> https://aistudio.google.com/prompts/1II32OEk3IicAQ1-VbHlkHXtRH28NDdHH

                    if CONSOLE:
                        # 1. Draw the stdout console
                        console_manager.draw_console(
                            console_obj=console_stdout, 
                            target_surface=combined_surface, 
                            font=console_font_1, 
                            start_x=0, 
                            start_y=1090, 
                            max_height=350, 
                            max_chars=50
                        )

                        if timeline_manager.is_intro_fx(current_pygame_time):
                            # variables for the console_filestream
                            start_x = 250
                            start_y = 300
                            max_height = 800
                            max_chars = 90
                            console_color = console_color_intro
                            console_filestream_font = console_font_4

                            if current_pygame_time < 6.4:
                                helper_functions.title_intro(
                                    console_surface_1, 
                                    current_pygame_time, 
                                    audio_path, #random_intro_title, 
                                    SCREEN_WIDTH, 
                                    SCREEN_HEIGHT
                                ) #audio_path

                            if current_pygame_time < 7.0:
                                console_filestream.update(chars_per_tick=5)
                                console_manager.draw_console(
                                    console_obj=console_filestream,
                                    target_surface=console_surface_1, 
                                    font=console_filestream_font, 
                                    start_x=start_x,
                                    start_y=start_y,
                                    max_height=max_height,
                                    max_chars=max_chars,
                                    color=console_color
                                )

                            # Full-screen only during the 7-second intro (for title_intro)
                            if update_console_this_frame:
                                console_texture_1.write(console_surface_1.get_view('1'))
                        else:
                            # 2. Draw the copy of stdout console
                            if DEBUG:
                                max_chars = 200
                            else:
                                max_chars = 60

                            # Clear leftover intro pixels from the GPU texture once at t = 7.0s
                            if not intro_cleared_once:
                                console_surface_1.fill(BLACK)
                                console_texture_1.write(console_surface_1.get_view('1'))
                                intro_cleared_once = True

                            if update_console_this_frame:
                                # 1. Render only the small stdout box and upload just that 900x200 rect
                                console_box_stdout.fill(BLACK)
                                console_manager.draw_console(
                                    console_obj=console_stdout,
                                    target_surface=console_box_stdout,
                                    font=console_font_2,
                                    start_x=0, start_y=0,
                                    max_height=BOX_STDOUT_RECT[3],
                                    max_chars=max_chars,
                                )
                                console_texture_1.write(console_box_stdout.get_view('1'), viewport=BOX_STDOUT_RECT)

                                # 2. Render only the small filestream box and upload just that 1100x700 rect
                                console_filestream.update(chars_per_tick=5)
                                console_box_stream.fill(BLACK)
                                console_manager.draw_console(
                                    console_obj=console_filestream,
                                    target_surface=console_box_stream,
                                    font=console_font_3,
                                    start_x=0, start_y=0,
                                    max_height=BOX_STREAM_RECT[3],
                                    max_chars=77,
                                    color=WHITE,
                                )
                                console_texture_1.write(console_box_stream.get_view('1'), viewport=BOX_STREAM_RECT)

                    #___APPLY_UI_AUDIO_BAR_VIZ___
                    current_amplitudes = [current_amplitude_bass, current_amplitude_snare, current_amplitude_hihat]
                    console_manager.audio_bar_visualizer(combined_surface, 3360, 500, current_amplitudes)

                    #__________________________________________________________________________________________________
                    #___ANUTTARA_VIMUTTI_LOGO___

                    if audio_time_elapsed >= ((audio_len*1000)-7000):
                       combined_surface.blit(mask_image_2, (0, 0))
                       u_enable_outro = 1

                    #u_enable_outro = 1


                    """if audio_time_elapsed >= 0 and audio_time_elapsed <= 7000:
                        combined_surface.blit(mask_image_2, (0, 0))
                    elif audio_time_elapsed >= ((audio_len*1000)-7000):
                       combined_surface.blit(mask_image_2, (0, 0))"""


                    """elif audio_time_elapsed >= 60000 and audio_time_elapsed <= 65000:
                        combined_surface.blit(mask_image_2, (0, 0))
                    elif audio_time_elapsed >= 120000 and audio_time_elapsed <= 125000:
                       combined_surface.blit(mask_image_2, (0, 0))
                    elif audio_time_elapsed >= 180000 and audio_time_elapsed <= 185000:
                        combined_surface.blit(mask_image_2, (0, 0))
                    elif audio_time_elapsed >= 240000 and audio_time_elapsed <= 245000:
                        combined_surface.blit(mask_image_2, (0, 0))
                    elif audio_time_elapsed >= 300000 and audio_time_elapsed <= 305000:
                       combined_surface.blit(mask_image_2, (0, 0))"""
                
                    #__________________________________________________________________________________________________
                    #___APPLY_ZOOM_EFFECT___
                    # to the COMBINED surface and blit to the real screen

                    needs_transform = False
                    angle_to_apply = 0
                    zoom_to_apply = 0

                    #___APPLY_ZOOM_FOR_BASS_AND_ROTATION_FOR_SNARE___
                    if apply_glitch_1 and apply_glitch_2:
                        needs_transform = True
                        zoom_to_apply = zoom_amount
                        rotate_angle_positive = 0
                        rotate_angle_negative = 0

                        rotate_angle_positive += current_amplitude_snare
                        rotate_angle_negative -= current_amplitude_snare

                        if (total_frame_count % 1 == 0) and bass_amplitude_delta >= 0.065 and \
                            bass_snare_delta >= 0.065 and bass_hihat_delta >= 0.065:
                            if snare_amplitude_delta >= 0.065:
                                mult = 1.20; random_rotate_orientation = 1
                            elif snare_amplitude_delta >= 0.075:
                                mult = 1.30; random_rotate_orientation = 2
                            elif snare_amplitude_delta >= 0.085:
                                mult = 1.40; random_rotate_orientation = 3
                            else:
                                random_rotate_orientation = 0
                        #else:
                        #    angle_to_apply = 0.0; random_rotate_orientation = 0
                        else:
                            mult = 1.05; random_rotate_orientation = random.randint(0, 3)

                        if random_rotate_orientation == 0:   angle_to_apply = rotate_angle_positive
                        elif random_rotate_orientation == 1: angle_to_apply = rotate_angle_negative
                        elif random_rotate_orientation == 2: angle_to_apply = min(1, rotate_angle_positive*mult)
                        elif random_rotate_orientation == 3: angle_to_apply = max(-1, rotate_angle_negative*mult)

                        #HIGH
                        #elif random_rotate_orientation == 2: angle_to_apply = min(3, rotate_angle_positive*mult)
                        #elif random_rotate_orientation == 3: angle_to_apply = max(-3, rotate_angle_negative*mult)


                    #___APPLY__ZOOM_FOR_BASS___
                    elif apply_glitch_1:
                        needs_transform = True
                        zoom_to_apply = zoom_amount
                        angle_to_apply = 0
    
                    #___APPLY_ZOOM_AND_ROTATION_FOR_SNARE___
                    elif apply_glitch_2:
                        needs_transform = False
                        zoom_to_apply = zoom_amount
                        rotate_angle_positive = 0
                        rotate_angle_negative = 0
                       
                        rotate_angle_positive += current_amplitude_snare
                        rotate_angle_negative -= current_amplitude_snare

                        if (total_frame_count % 1 == 0) and bass_amplitude_delta >= 0.075 and \
                           bass_snare_delta >= 0.075 and bass_hihat_delta >= 0.075:
                            if snare_amplitude_delta >= 0.075:
                                mult = 1.20; random_rotate_orientation = 0
                            elif snare_amplitude_delta >= 0.085:
                                mult = 1.30; random_rotate_orientation = 3
                            elif snare_amplitude_delta >= 0.095:
                                mult = 1.40; random_rotate_orientation = 2
                            else:
                                random_rotate_orientation = 1
                        else:
                            mult = 1.05; random_rotate_orientation = random.randint(0, 3) 
                    #else:
                        #    angle_to_apply = 0.0; random_rotate_orientation = 1

                        if random_rotate_orientation == 0:   angle_to_apply = rotate_angle_positive
                        elif random_rotate_orientation == 1: angle_to_apply = rotate_angle_negative
                        elif random_rotate_orientation == 2: angle_to_apply = min(1, rotate_angle_positive*mult)
                        elif random_rotate_orientation == 3: angle_to_apply = max(-1, rotate_angle_negative*mult)

                        # HIGH
                        #elif random_rotate_orientation == 2: angle_to_apply = min(3, rotate_angle_positive*mult)
                        #elif random_rotate_orientation == 3: angle_to_apply = max(-3, rotate_angle_negative*mult)

                    angle_to_apply = angle_to_apply * 0.6

                    #______________________________________________________________________________________________________
                    #___LEFT MATRIX CODE___

                    if last_matrix_code_timing <= 1000:
                        # Random chance to add overlays (e.g., 15% per frame; adjust for density)
                        if random.random() < 0.60:
                            num_chars = random.randint(1, 30)  # How many to add this frame
                            screen_width, screen_height = screen.get_size()  # Use actual screen dims
    
                            for _ in range(num_chars):
                                random_font = random.randint(1, 9)
                                if random_font == 1: font = font_1
                                elif random_font == 2: font = font_2
                                elif random_font == 3: font = font_3
                                elif random_font == 4: font = font_4
                                elif random_font == 5: font = font_5
                                elif random_font == 6: font = font_6
                                elif random_font == 7: font = font_7
                                elif random_font == 8: font = font_8
                                elif random_font == 9: font = font_9

                                char = random.choice(matrix_chars)
                                # Random position, offset by font size to avoid clipping
                                font_size = font.get_height()  # Dynamic based on font
                                #x = random.randint(0, screen_width - font_size)

                                if video_width_left == 2560:
                                    x = random.randint(0, 420 - font_size)
                                elif video_width_left == 1504:
                                    x = random.randint(0, 480 - font_size)
                                elif video_width_left == 1510:
                                    x = random.randint(0, 480 - font_size)
                                elif video_width_left == 1376:
                                    x = random.randint(0, 550 - font_size)
                                elif video_width_left == 1280:
                                    x = random.randint(0, 600 - font_size)

                                elif video_width_right == 1504:
                                    x = random.randint(0, 480 - font_size)
                                elif video_width_right == 1510:
                                    x = random.randint(0, 480 - font_size)
                                elif video_width_right == 1376:
                                    x = random.randint(0, 550 - font_size)
                                elif video_width_right == 1280:
                                    x = random.randint(0, 600 - font_size)

                                elif video_width_left in (1120, 1122) and video_width_right in (1120, 1122):
                                    x = random.randint(0, 320 - font_size)
                                else:
                                    x = random.randint(0, 300 - font_size)

                                y = random.randint(0, screen_height - font_size)
        
                                # Get pre-rendered surface instead of rendering it live!
                                random_font_idx = random_font - 1 # Arrays are 0-indexed
                                color_choice = 1 if random.randint(0, 1) == 1 else 2
                                char_surface = MATRIX_GLYPH_CACHE[color_choice][random_font_idx][char]
                                combined_surface.blit(char_surface, (x, y))

                    #______________________________________________________________________________________________________
                    #___RIGHT MATRIX CODE___

                    if last_matrix_code_timing <= 1000:
                        # Random chance to add overlays (e.g., 15% per frame; adjust for density)
                        if random.random() < 0.60:
                            num_chars = random.randint(1, 30)  # How many to add this frame
                            screen_width, screen_height = screen.get_size()  # Use actual screen dims
    
                            for _ in range(num_chars):
                                random_font = random.randint(1, 9)
                                if random_font == 1: font = font_1
                                elif random_font == 2: font = font_2
                                elif random_font == 3: font = font_3
                                elif random_font == 4: font = font_4
                                elif random_font == 5: font = font_5
                                elif random_font == 6: font = font_6
                                elif random_font == 7: font = font_7
                                elif random_font == 8: font = font_8
                                elif random_font == 9: font = font_9

                                char = random.choice(matrix_chars)
                                # Random position, offset by font size to avoid clipping
                                font_size = font.get_height()  # Dynamic based on font
                                #x = random.randint(0, screen_width - font_size)

                                if video_width_left == 2560:
                                    x = screen_width - random.randint(0, 420 - font_size)
                                elif video_width_left == 1504:
                                    x = screen_width - random.randint(0, 480 - font_size)
                                elif video_width_left == 1510:
                                    x = screen_width - random.randint(0, 480 - font_size)
                                elif video_width_left == 1376:
                                    x = screen_width - random.randint(0, 550 - font_size)
                                elif video_width_left == 1280:
                                    x = screen_width - random.randint(0, 600 - font_size)

                                elif video_width_left == 1504:
                                    x = screen_width - random.randint(0, 480 - font_size)
                                elif video_width_left == 1510:
                                    x = screen_width - random.randint(0, 480 - font_size)
                                elif video_width_right == 1376:
                                    x = screen_width - random.randint(0, 550 - font_size)
                                elif video_width_right == 1280:
                                    x = screen_width - random.randint(0, 600 - font_size)

                                elif video_width_left in (1120, 1122) and video_width_right in (1120, 1122):
                                    x = screen_width - random.randint(0, 320 - font_size)
                                else:
                                    x = screen_width - random.randint(0, 300 - font_size)

                                y = random.randint(0, screen_height - font_size)

                                # Get pre-rendered surface instead of rendering it live!
                                random_font_idx = random_font - 1 # Arrays are 0-indexed
                                color_choice = 1 if random.randint(0, 1) == 1 else 2
                                char_surface = MATRIX_GLYPH_CACHE[color_choice][random_font_idx][char]
                                combined_surface.blit(char_surface, (x, y))

                        last_matrix_code_timing = 0
                    elif last_matrix_code_timing >= 1000 and last_matrix_code_timing <= 10000:
                        last_matrix_code_timing += 0.5
                    elif last_matrix_code_timing >= 10000:
                        last_matrix_code_timing = 0
                    else:
                        last_matrix_code_timing += 0.5

                    #___VERTICAL_TEXT_RENDER_IF_1440p___
                    if video_width_left == 2560:
                        if current_time_left >= int(video_left.duration/1.5):
                            helper_functions.render_text_vertical(
                                combined_surface, 
                                random_text_string_3, 
                                70, 420, 0, -90
                            )

                    #___HORIZONTAL_TEXT_RENDER___
                    if audio_time_elapsed >= 7000:
                        if video_width_left in (1120, 1122) and video_width_right in (1120, 1122):
                            if render_text_flag == 1 and random.randint(0, 3) == 3:
                                if current_time_left >= int(video_left.duration/2.5):
                                    tmp_pos_x = 1500
                                    tmp_pos_y = 500

                                    if text_pos_flag == 1:
                                        text_x = tmp_pos_x + text_pos_offset_x
                                        text_y = tmp_pos_y
                                    elif text_pos_flag == 2:
                                        text_x = tmp_pos_x 
                                        text_y = tmp_pos_y + text_pos_offset_x
                                    elif text_pos_flag == 3:
                                        text_x = tmp_pos_x - text_pos_offset_x
                                        text_y = tmp_pos_y
                                    elif text_pos_flag == 4:
                                        text_x = tmp_pos_x 
                                        text_y = tmp_pos_y - text_pos_offset_y
                                    elif text_pos_flag == 5:
                                        text_x = tmp_pos_x + text_pos_offset_x
                                        text_y = tmp_pos_y + text_pos_offset_y
                                    elif text_pos_flag == 6:
                                        text_x = tmp_pos_x - text_pos_offset_x
                                        text_y = tmp_pos_y - text_pos_offset_y

                                    helper_functions.render_text_horizontal(
                                        combined_surface, 
                                        f"{random_text_string_1}:{random_text_string_2}", 
                                        80, text_x, text_y, -90
                                    )

                    #song_title = audio_path.split('/')[-1]
                    #song_title = song_title.split('.wav')[0]
                    #helper_functions.render_white_text_horizontal(screen, f"{song_title}", 40, 1500, 10)

                    fps_debug.append(clock.get_fps())
                    if DEBUG: # or \
                       #video_width_vertical_triune_1 == 928 or video_width_right == 928 or \
                       #video_width_vertical_triune_1 == 960 or video_width_right == 960:
                        # Display FPS counter                    
                        fps = "FPS: {:.2f}".format(clock.get_fps())
                        fps_text = debug_font.render(f"{fps} | L: {video_queue_left.qsize()}/{MAX_CACHE_SIZE} <> R: {video_queue_right.qsize()}/{MAX_CACHE_SIZE} | video_width_left: {video_width_left} | video_width_right: {video_width_right} | video_width_vertical_triune_1: {video_width_vertical_triune_1} | glitch_type_left: {glitch_type_left} | glitch_type_right: {glitch_type_right}", True, (255, 255, 255))
                        combined_surface.blit(fps_text, (10, 10))

                    #______________________________________________________________________________________________________
                    #___APPLY_FLASH_EFFECT___

                    if apply_glitch_1 or apply_glitch_2 or apply_glitch_3:
                        #sync_value_1 = 1.0
                        sync_value_1 = current_amplitude_bass
                    else:
                        sync_value_1 = 0.0

                    if apply_glitch_2:
                        #sync_value_2 = 1.0
                        sync_value_2 = current_amplitude_snare
                    else:
                        sync_value_2 = 0.0

                    #__OPTIMIZED__
                    if apply_flash_1 and apply_flash_2 and apply_flash_3:
                        sync_value_3 = 0.10 + math.sqrt(max(current_amplitude_bass, current_amplitude_snare, current_amplitude_hihat))
                    elif apply_flash_1 and apply_flash_2:
                        sync_value_3 = 0.10 + math.sqrt(max(current_amplitude_bass, current_amplitude_snare))
                    elif apply_flash_1 and apply_flash_3:
                        sync_value_3 = 0.10 + math.sqrt(max(current_amplitude_bass, current_amplitude_hihat))
                    elif apply_flash_2 and apply_flash_3:
                        sync_value_3 = 0.10 + math.sqrt(max(current_amplitude_snare, current_amplitude_hihat))
                    elif apply_flash_1: # BASS
                        sync_value_3 = 0.10 + math.sqrt(current_amplitude_bass)
                    elif apply_flash_3: # HIHAT
                        sync_value_3 = 0.10 + math.sqrt(current_amplitude_hihat)
                    elif apply_flash_2:
                        sync_value_3 = 0.07 + math.sqrt(current_amplitude_snare)
                        sync_value_3 = max(0.0, min(1.0, sync_value_3))
                    else:
                        sync_value_3 = 0.0

                    audio_sync_data: dict[str, float] = {
                        'sync_value_1': sync_value_1,
                        'sync_value_2': sync_value_2,
                        'sync_value_3': sync_value_3,
                    }
    
                    #______________________________________________________________________________________________________
                    #___APPLY_CONTROLLER_RUMBLE___(vibrotactile)

                    xbox_1_connected = xbox_rumble_1.is_connected()
                    xbox_2_connected = xbox_rumble_2.is_connected()
                    xbox_active = xbox_1_connected or xbox_2_connected
                    hf8_active = hf8_seat.is_connected()

                    if xbox_active:
                        _, _, _, rumble_xbox_left_sync, rumble_xbox_right_sync, \
                        prev_amplitude_bass_rumble_xbox, prev_amplitude_snare_rumble_xbox, \
                        anim_data_index_1_rumble_xbox, anim_data_index_2_rumble_xbox, \
                        anim_data_index_3_rumble_xbox = haptics_manager.Get_Rumble_Sync(
                            anim_data_1, anim_data_2, anim_data_3, 
                            anim_data_index_1_rumble_xbox, anim_data_index_2_rumble_xbox, anim_data_index_3_rumble_xbox,
                            anim_max_index_1_rumble_xbox, anim_max_index_2_rumble_xbox, anim_max_index_3_rumble_xbox,
                            prev_amplitude_bass_rumble_xbox, prev_amplitude_snare_rumble_xbox,
                            audio_time_elapsed_rumble_xbox
                        )

                        target_left_force, target_left_duration = rumble_xbox_left_sync
                        target_right_force, target_right_duration = rumble_xbox_right_sync
                        #print(f"rumble_left_sync: {rumble_xbox_left_sync}")
                        #print(f"rumble_right_sync: {rumble_xbox_right_sync}")

                        # 2. Finally, apply the requested rumbles!
                        if target_left_force > 0.7 and target_right_force > 0.7:
                            if xbox_1_connected:
                                xbox_rumble_1.rumble_left(force=1.0, duration=0.09) #duration=0.08)
                                xbox_rumble_1.rumble_right(force=1.0, duration=0.09) # duration=0.08)
                            if xbox_2_connected:
                                xbox_rumble_2.rumble_left(force=1.0, duration=0.09) #duration=0.08)
                                xbox_rumble_2.rumble_right(force=1.0, duration=0.09) #duration=0.08)
                        else:
                            if target_left_force > 0.0:
                                if xbox_1_connected:
                                    xbox_rumble_1.rumble_left(force=target_left_force, duration=target_left_duration)
                                if xbox_2_connected:
                                    xbox_rumble_2.rumble_left(force=target_left_force, duration=target_left_duration)

                            if target_right_force > 0.0:
                                if xbox_1_connected:
                                    xbox_rumble_1.rumble_right(force=target_right_force, duration=target_right_duration)
                                if xbox_2_connected:
                                    xbox_rumble_2.rumble_right(force=target_right_force, duration=target_right_duration)

                        # 3. Always run update to handle shutting them down when timers expire
                        if xbox_1_connected:
                            xbox_rumble_1.update()
                        if xbox_2_connected:
                            xbox_rumble_2.update()

                    if hf8_active:
                        rumble_hf8_bass, rumble_hf8_snare, rumble_hf8_hihat, _, _, \
                        prev_amplitude_bass_rumble_hf8, prev_amplitude_snare_rumble_hf8, \
                        anim_data_index_1_rumble_hf8, anim_data_index_2_rumble_hf8, \
                        anim_data_index_3_rumble_hf8 = haptics_manager.Get_Rumble_Sync(
                            anim_data_1, anim_data_2, anim_data_3, 
                            anim_data_index_1_rumble_hf8, anim_data_index_2_rumble_hf8, anim_data_index_3_rumble_hf8,
                            anim_max_index_1_rumble_hf8, anim_max_index_2_rumble_hf8, anim_max_index_3_rumble_hf8,
                            prev_amplitude_bass_rumble_hf8, prev_amplitude_snare_rumble_hf8,
                            audio_time_elapsed_rumble_hf8
                        )

                        if rumble_hf8_bass[0] > 0.7 and max(rumble_hf8_snare[0], rumble_hf8_hihat[0]) > 0.7:
                            #hf8_seat.update(bass_sync=(1.0, 0.08), snare_sync=(1.0, 0.08), hihat_sync=(1.0, 0.08))
                            hf8_seat.update(bass_sync=(1.0, 0.09), snare_sync=(1.0, 0.09), hihat_sync=(1.0, 0.09)) 
                        else:
                            hf8_seat.update(bass_sync=rumble_hf8_bass, snare_sync=rumble_hf8_snare, hihat_sync=rumble_hf8_hihat) 

                    #______________________________________________________________________________________________________

                    # Clear screen every frame
                    main_ctx.clear(0.0, 0.0, 0.0)

                    render_texture.write(combined_surface.get_view('1'))

                    console_textures = []
                    if CONSOLE:
                        if audio_time_elapsed >= ((audio_len*1000)-7000):
                            if not console_mask_outro_uploaded:
                                #___ANUTTARA_VIMUTTI_LOGO___
                                console_surface_mask.fill(BLACK)
                                console_surface_mask.blit(mask_image_2, (0, 0))
                                console_texture_mask.write(console_surface_mask.get_view('1'))
                                console_mask_outro_uploaded = True
                        elif not console_mask_uploaded:
                            console_texture_mask.write(console_surface_mask.get_view('1'))
                            console_mask_uploaded = True

                        console_textures.append(console_texture_1)
                        console_textures.append(console_texture_mask)

                    #render_texture.use(0)

                
                    #main_ctx.disable(moderngl.DEPTH_TEST)

                    # Tell ModernGL to enable blending
                    #main_ctx.enable(moderngl.BLEND)

                    # Set the blending mode to standard Alpha Blending
                    #main_ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
                    #main_ctx.blend_func = moderngl.ONE, moderngl.ONE
                    
                    if current_amplitude_bass >= THRESHOLD_BASS_POSITIVE:
                        cycle_position = total_frame_count % 6
                        if cycle_position < 2:
                            zoom_direction = "vertical_stretch"
                        elif cycle_position < 4:
                            zoom_direction = "horizontal_stretch"
                        else:
                            zoom_direction = "equal"
                    else:
                        cycle_position = total_frame_count % 6
                        if cycle_position < 2:
                            zoom_direction = "vertical_squeeze"
                        elif cycle_position < 4:
                            zoom_direction = "horizontal_squeeze"
                        else:
                            zoom_direction = "equal"

                    # --- Base default values for normal frames ---
                    u_pixel_offset = (0.0, 0.0)
                    u_target_size = (screen_w, screen_h)
                    u_angle_deg = 0.0
                    u_pivot = (0.5, 0.5)

                    if apply_glitch_1 and apply_glitch_2:
                        # 1. Start with the base zoom applied equally to both axes
                        zoom_w = zoom_to_apply
                        zoom_h = zoom_to_apply
                    
                        # 2. Calculate a subtle distortion delta to lessen the radical impact.
                        # We use abs() so the stretch logic remains visually consistent 
                        # whether zoom_to_apply is currently positive or negative.
                        # (e.g., 20% of the zoom + 2 baseline pixels)
                        if zoom_to_apply <= 20:
                            distortion = int(abs(zoom_to_apply) * 0.10) + 1
                        else:
                            distortion = int(abs(zoom_to_apply) * 0.12) + 2

                        # 3. Apply the stretch/squeeze by slightly modifying the axes, 
                        # rather than discarding the zoom completely on one axis.
                        if zoom_direction == "vertical_stretch":
                            zoom_h += distortion
                            zoom_w -= distortion
                        elif zoom_direction == "horizontal_stretch":
                            zoom_w += distortion
                            zoom_h -= distortion
                        elif zoom_direction == "vertical_squeeze":
                            zoom_h -= distortion
                            zoom_w += distortion
                        elif zoom_direction == "horizontal_squeeze":
                            zoom_w -= distortion
                            zoom_h += distortion

                        # 4. Calculate final dimensions
                        new_width = screen_w + zoom_w
                        new_height = screen_h + zoom_h
                        
                        # 5. Calculate mathematically perfect centering offsets 
                        # based on the actual distorted dimensions
                        offset_x = (screen_w - new_width) // 2
                        offset_y = (screen_h - new_height) // 2

                        u_target_size = (new_width, new_height)
                        u_pixel_offset = (offset_x, offset_y)

                        u_angle_deg = angle_to_apply
                        u_pivot = (0.5, 0.5)

                    elif apply_glitch_1:
                        # 1. Start with the base zoom applied equally to both axes
                        zoom_w = zoom_to_apply
                        zoom_h = zoom_to_apply
                        
                        # 2. Calculate a subtle distortion delta to lessen the radical impact.
                        # We use abs() so the stretch logic remains visually consistent 
                        # whether zoom_to_apply is currently positive or negative.
                        # (e.g., 20% of the zoom + 2 baseline pixels)
                        if zoom_to_apply <= 20:
                            distortion = int(abs(zoom_to_apply) * 0.10) + 1
                        else:
                            distortion = int(abs(zoom_to_apply) * 0.12) + 2

                        # 3. Apply the stretch/squeeze by slightly modifying the axes, 
                        # rather than discarding the zoom completely on one axis.
                        if zoom_direction == "vertical_stretch":
                            zoom_h += distortion
                            zoom_w -= distortion
                        elif zoom_direction == "horizontal_stretch":
                            zoom_w += distortion
                            zoom_h -= distortion
                        elif zoom_direction == "vertical_squeeze":
                            zoom_h -= distortion
                            zoom_w += distortion
                        elif zoom_direction == "horizontal_squeeze":
                            zoom_w -= distortion
                            zoom_h += distortion

                        # 4. Calculate final dimensions
                        new_width = screen_w + zoom_w
                        new_height = screen_h + zoom_h
                        
                        # 5. Calculate mathematically perfect centering offsets 
                        # based on the actual distorted dimensions
                        offset_x = (screen_w - new_width) // 2
                        offset_y = (screen_h - new_height) // 2

                        u_target_size = (new_width, new_height)
                        u_pixel_offset = (offset_x, offset_y)

                        u_angle_deg = 0.0
                        u_pivot = (0.5, 0.5)

                    elif apply_glitch_2:
                        new_width = screen_w + zoom_to_apply
                        new_height = screen_h + zoom_to_apply
                        offset_x = (screen_w - new_width) // 2
                        offset_y = (screen_h - new_height) // 2
    
                        # THE SECRET SAUCE RETAINED: 
                        # Offset is based on zoomed size, but target size is unscaled!
                        u_target_size = (screen_w, screen_h)
                        u_pixel_offset = (offset_x, offset_y)
                        u_angle_deg = angle_to_apply
                        #u_pivot = (0.0, 0.0)
                        u_pivot = (0.5, 0.5) 
                        # THIS u_pivot = (0.5, 0.5) SEEMS TO WORK HERE 
                        # THE KEY IS u_target_size = (screen_w, screen_h) 

                    # FOR TESTING PURPOSES tilt from right-top corner 10deg
                    #u_pixel_offset = (0, 0)
                    #u_angle_deg = 10.0
                    #u_pivot = (0.5, 0.5)

                    #print(f">> u_target_size: {u_target_size} | u_pixel_offset: {u_pixel_offset}")
                    #print(f">> u_angle_deg: {u_angle_deg} | u_pivot: {u_pivot}")             
                
                    timeline_manager.update(
                        current_time=current_pygame_time, 
                        audio_amp_top=audio_amp_top, 
                        audio_amp_bottom=audio_amp_bottom, 
                        audio_sync_data=audio_sync_data,
                        angle_deg=u_angle_deg,
                        pivot=u_pivot,
                        pixel_offset=u_pixel_offset,
                        target_size=u_target_size,
                        enable_outro=u_enable_outro,
                        render_texture=render_texture,
                        console_texture=console_textures
                    )

                    if timeline_manager.is_main_sequence_event(current_pygame_time) and (current_time_left == 0 or current_time_right == 0):
                        main_ctx.clear(1, 1, 1)

                    # --- multimonitor ---
                    if multimonitor_support:
                        # Publish sync state to external monitors immediately
                        if shm is not None:
                            sim_time = current_pygame_time
                            struct.pack_into(
                                SYNC_FORMAT, shm.buf, 0,
                                sim_time,
                                audio_sync_data["sync_value_1"],
                                audio_sync_data["sync_value_2"],
                                audio_sync_data["sync_value_3"],
                                1.0
                            )
                        for mon_idx, p in workers:
                            if not p.is_alive() and p.pid not in dead_workers_logged:
                                dead_workers_logged.add(p.pid)
                                msg = (
                                    f"flash_worker (mon={mon_idx}, pid={p.pid}) exited unexpectedly "
                                    f"with exitcode={p.exitcode} at sim_time={sim_time:.2f}s "
                                    f"song='{os.path.basename(audio_path)}'"
                                )
                                main_logger.error(msg)
                                print(f"[ERROR] {msg}")
                    # ---

                    pygame.display.flip()

                clock.tick(48) #video.fps)  # Limit frame rate

        #______________________________________________________________________________________________________
        #___CLEAN_UP___________________

        # --- multimonitor ---
        if multimonitor_support:
            # Signal workers to exit cleanly
            struct.pack_into(SYNC_FORMAT, shm.buf, 0, sim_time, 0.0, 0.0, 0.0, -1.0)
            for _, p in workers:
                p.join(timeout=2.0)

            shm.close()
            shm.unlink()
        # ---

        render_texture.release()

        if CONSOLE:
            console_texture_1.release()
            console_texture_mask.release()

        shader_cache.release_all()
        main_ctx.release()

        if fps_debug:
            max_fps = max(fps_debug)
            min_fps = min(fps_debug)
            avg_fps = statistics.mean(fps_debug)

            print(f"MAX_FPS: {max_fps}")
            print(f"MIN_FPS: {min_fps}")
            print(f"AVG_FPS: {avg_fps}")
            print(f"  skipped_frames: {int(skipped_frames/1000)}")

        hf8_seat.stop()

        # Stop asking the callback for data and let it finish its current cycle
        stream.stop()
        stream.close()    # Close the connection to WASAPI/PortAudio completely
        del my_song_array # Free up RAM by deleting song audio data

        video_manager.safe_close_clip(video_left)
        video_manager.safe_close_clip(video_right)
        video_manager.safe_close_clip(video_vertical_triune_1)

        video_manager.safe_close_clip(matrix_code_video_left)
        video_manager.safe_close_clip(matrix_code_video_right)

        video_stop_event.set()

        print("Emptying cache and closing background processes (L)...")
        drain_video_queue(video_queue_left)
        loader_thread_left.join(timeout=1.0)
        drain_video_queue(video_queue_left)

        print("Emptying cache and closing background processes (R)...")
        drain_video_queue(video_queue_right)
        loader_thread_right.join(timeout=1.0)
        drain_video_queue(video_queue_right)

        print("Emptying cache and closing background processes (TRI)...")
        drain_video_queue(video_queue_triune)
        loader_thread_triune.join(timeout=1.0)
        drain_video_queue(video_queue_triune)

        executor.shutdown(wait=True)

        print(f"log_accumulated_video_filenames_left_LEN: {len(log_accumulated_video_filenames_left)}")
        print(f"log_accumulated_video_filenames_right_LEN: {len(log_accumulated_video_filenames_right)}")
        helper_functions.Log_Neural_Indices(log_accumulated_video_filenames_left)
        helper_functions.Log_Neural_Indices(log_accumulated_video_filenames_right)

    except Exception:
        main_logger.exception("Unhandled exception in play_video_fullscreen")
        traceback.print_exc()
        hf8_seat.stop()
        xbox_rumble_1.stop()
        xbox_rumble_2.stop()
        exit_signal = True

    finally:
        sys.stdout = orig_stdout

        if multimonitor_support and shm is not None:
            try:
                struct.pack_into(SYNC_FORMAT, shm.buf, 0, sim_time, 0.0, 0.0, 0.0, -1.0)
            except Exception:
                pass
            for _, p in workers:
                p.join(timeout=2.0)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=1.0)
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except FileNotFoundError:
                pass
            except Exception:
                pass

        if pygame.display.get_init():
            pygame.display.quit()

    return exit_signal

def run_video_init():
    #______________________________________________________________________________________________________
    # ___LOAD_CONFIG_FROM_CACHE____
    cached_vars = config.load_paths_from_cache()

    # dynamically shuffled per run
    random.shuffle(cached_vars["neural_indices_filenames_all"])

    # Assign out to your isolated variables exactly as they were named originally
    neural_indices_filenames_all     = cached_vars.get("neural_indices_filenames_all", [])
    video_filenames_all_left         = cached_vars.get("video_filenames_all_left", [])
    video_filenames_left_replacement = cached_vars.get("video_filenames_left_replacement", [])
    video_filenames_static           = cached_vars.get("video_filenames_static", [])
    video_base_filenames_static      = cached_vars.get("video_base_filenames_static", [])
    video_filenames_all_right        = cached_vars.get("video_filenames_all_right", [])
    video_filenames_all_vertical     = cached_vars.get("video_filenames_all_vertical", [])

    #______________________________________________________________________________________________________
    #___LOAD_NEURAL_JSON_LEFT______

    video_filenames_left = video_filenames_all_left[:]
    num_videos_left = len(video_filenames_left)

    unique_top_signal_indices = load_neural_indices_json(
        random.choice(neural_indices_filenames_all), 
        ceiling=num_videos_left
    )
    print(f"PRIOR 2026-10-29_EXPERIMENT: {len(unique_top_signal_indices)}")

#_______NEW_QUANTUM_EXP_2026-10-29_______

    available_neural_indices = list(dict.fromkeys(unique_top_signal_indices[:]))
    print(f"2026-10-29_EXPERIMENT: {len(available_neural_indices)}")

    # --- NEW FILLING LOGIC ---
    selected_neural_indices = filter_through_quantum_black_box(available_neural_indices, 500)

    random.shuffle(video_filenames_left)
    unique_top_signal_filenames = []
    for index in selected_neural_indices:
        unique_top_signal_filenames.append(video_filenames_left[index])
    video_filenames_left = unique_top_signal_filenames
    print(f"{len(video_filenames_left)}")
#________________________________________

    #______________________________________________________________________________________________________
    #___LOAD_NEURAL_JSON_RIGHT_____

    video_filenames_right = video_filenames_all_right[:]
    num_videos_right = len(video_filenames_right)

    unique_top_signal_indices = load_neural_indices_json(
        random.choice(neural_indices_filenames_all), 
        ceiling=num_videos_right
    )
    print(f"PRIOR 2026-04-28_EXPERIMENT: {len(unique_top_signal_indices)}")

#_______NEW_QUANTUM_EXP_2026-10-29_______
  
    available_neural_indices = list(dict.fromkeys(unique_top_signal_indices[:]))
    print(f"2026-10-29_EXPERIMENT: {len(available_neural_indices)}")

    # --- NEW FILLING LOGIC ---
    selected_neural_indices = filter_through_quantum_black_box(available_neural_indices, 500)

    random.shuffle(video_filenames_right)
    unique_top_signal_filenames = []
    for index in selected_neural_indices:
        unique_top_signal_filenames.append(video_filenames_right[index])
    video_filenames_right = unique_top_signal_filenames
    print(f"{len(video_filenames_right)}")
#________________________________________

    #______________________________________________________________________________________________________
    #___SELECT_200_ENTRIES_LEFT____

    # --- Calculate the start index for the main list ---
    max_start_index = max(0, len(video_filenames_left) - 200)
    start_index = random.randint(0, max_start_index)
    print(f"start_index: {start_index}")
    video_filenames_left = video_filenames_left[start_index : start_index + 200]
    print(f"{len(video_filenames_left)}")

    #___FRESH_REPLACEMENT_POOL_FOR_STATIC___
    # Must limit the amount of these from orig pool size (20K)
    # to 20 items or so to not overwhelm the selection
    # when other types of videos are in < 20K items

    if SHIFT_STATIC == 1:
        print(f"FRESH_BEFORE: {len(video_filenames_left_replacement)}")
        # --- Filter out items in video_filenames_left ---
        random.shuffle(video_filenames_left_replacement)
        video_filenames_left_replacement_src = []
        for each in video_filenames_left_replacement:
            if each not in video_filenames_left:
                video_filenames_left_replacement_src.append(each)
        random.shuffle(video_filenames_left_replacement_src)
        num_videos_replacement_src = len(video_filenames_left_replacement_src)
        print(f"FRESH_AFTER: {num_videos_replacement_src}")

        # --- NEW FILLING LOGIC ---
        available_neural_indices = load_neural_indices_json(
            random.choice(neural_indices_filenames_all), 
            ceiling=num_videos_replacement_src 
        )
        selected_neural_indices = filter_through_quantum_black_box(available_neural_indices, 500)

        selected_replacement_filenames = []
        for index in selected_neural_indices:
            selected_replacement_filenames.append(video_filenames_left_replacement_src[index])

        video_filenames_left = video_manager.Shift_Static_Position(
            video_filenames_left,
            video_base_filenames_static,
            selected_replacement_filenames
        )

    #______________________________________________________________________________________________________
    #___SELECT_200_ENTRIES_RIGHT___

    max_start_index = max(0, len(video_filenames_right) - 200)
    start_index = random.randint(0, max_start_index)
    video_filenames_right = video_filenames_right[start_index : start_index + 200]

    num_videos_left  = len(video_filenames_left)
    num_videos_right = len(video_filenames_right)
    print(f"FOO_LEFT: {num_videos_left}")
    print(f"FOO_RIGHT: {num_videos_right}")

    return video_filenames_left, video_filenames_right



if __name__ == '__main__':

    # --- multimonitor ---
    mp.freeze_support()
    # ---

    if sys.stdout and getattr(sys.stdout, "encoding", None) != 'utf-8':
        sys.stdout.reconfigure(encoding='utf-8')

    init_dpi_and_sdl()
    pygame.init()

    config = Config(NSFW=False)
    config_shader_path_glsl = config.get("shader_path", {}).get("shader_path_glsl")

    if not PLAYLIST:
        audio_base_folder = config.get("audio_filepaths", {}).get("music_folder")
        audio_sync_data_base_folder = config.get("audio_filepaths", {}).get("sync_folder")
        from audio_vars import *
        audio_base_filename = audio_path.replace("\\", "/").split("/")[-1]
        audio_base_filename = audio_base_filename.split(".mp3")[0] if ".mp3" in audio_path else audio_base_filename.split(".wav")[0]
        print(f"audio_base_filename = {audio_base_filename}")

    # Initialize our non-blocking rumble managers
    xbox_rumble_1 = haptics_manager.XboxControllerRumble(controller_id=0)
    xbox_rumble_2 = haptics_manager.XboxControllerRumble(controller_id=1)
    hf8_seat = haptics_manager.HF8SerialRumble()
    
    """audio_base_folder = config.get("audio_filepaths", {}).get("music_folder")
    audio_sync_data_base_folder = config.get("audio_filepaths", {}).get("sync_folder")

    from audio_vars import *
   

# TEST THESE AND DOWNLOAD LATER FROM SUNO IF NEED BE
# THESE ARE 16-bit SRC ON RTX 2070
#audio_path = f"{audio_base_folder_}/Glitch 4721.wav"						# Ok'ish
#audio_path = f"{audio_base_folder_}/The Fairy in the Machine.wav"				# OK'ish
#audio_path = f"{audio_base_folder_}/The Saptarishi Vector.wav"					# OK'ish

#audio_path = f"{audio_base_folder_}/Re_ Manifestation [Glitch].wav"				# OK'ish "jazzy" SYNC OVERSHOOTS
#audio_path = f"{audio_base_folder_}/M Y T H O G E N E S I S __ . E X E.wav"			# OK'ish "on the odd-side"
    

    audio_path = "G:/SUNO_32-BIT_AUDIO/CORE/0 SC²ATTER_VARSIS.wav" 
    video_filenames_left, video_filenames_right = run_video_init()
    play_video_fullscreen(video_filenames_left, video_filenames_right, audio_path)

    hf8_seat.close()
    xbox_rumble_1.stop()
    xbox_rumble_2.stop()
    pygame.quit()
    sys.exit()"""
    

####____PLAYLIST____####

#### >>>>> 2026-11-26:
#use in intro
#	light_tunnel_252.txt
#	gaz_shader_77
#       bw_vortex.txt
# TRY rainbow vortex + zoom/rot


    NUM_SESSIONS = 2
    #NUM_SESSIONS = 1

    session_precalc_data = []
    for i in range(NUM_SESSIONS):
        session_precalc_data.append(run_video_init())

#_____________________________

    EVERYTHING         = False
    CORE_EDITION       = False
    SUMMER_EDITION     = True
    PSY_TRANCE_EDITION = False
    HARDWAVE_EDITION   = False
    CUSTOM_EDITION     = False

    #audio_base_folder = config.get("audio_filepaths", {}).get("music_folder")
    
    # DUE TO THE LACK OF STORAGE 3 PLACES | 2026-11-21: MOVED ALL TO G:/
    audio_base_folder_1 = "G:/SUNO_32-BIT_AUDIO" # CORE + CUSTOM
    audio_base_folder_2 = "G:/SUNO_32-BIT_AUDIO" # SUMMER
    audio_base_folder_3 = "G:/SUNO_32-BIT_AUDIO" # HARDWAVE + PSY_TRANCE

    audio_sync_data_base_folder = config.get("audio_filepaths", {}).get("sync_folder")

    from audio_vars_playlist import *

    # 1. Map editions to their corresponding lists, types, and base folders.
    playlist_configs = [
        (CORE_EDITION,       SUNO_AUDIO_CORE,       "CORE",       audio_base_folder_1),
#        (CORE_EDITION,       songs_supagood,       "CORE",       audio_base_folder_1),
        (SUMMER_EDITION,     SUNO_AUDIO_SUMMER,     "SUMMER",     audio_base_folder_2),
        (PSY_TRANCE_EDITION, SUNO_AUDIO_PSY_TRANCE, "PSY_TRANCE", audio_base_folder_3),
        (HARDWAVE_EDITION,   SUNO_AUDIO_HARDWAVE,   "HARDWAVE",   audio_base_folder_3),
        (CUSTOM_EDITION,     SUNO_AUDIO_CUSTOM,     "CUSTOM",     audio_base_folder_1),
    ]

    songs_all_random = []

    # 2. Dynamically build the list
    for is_active, song_list, p_type, base_folder in playlist_configs:
        # If this specific edition is active, OR we want everything:
        if is_active or EVERYTHING:
        
            # Attach the metadata to every filename on the fly
            songs_all_random.extend([
                {"filename": f, "type": p_type, "base_folder": base_folder} 
                for f in song_list
            ])
        
            # If we are NOT in EVERYTHING mode, stop checking after the first match.
            # This perfectly mimics your original 'if/elif' chain logic.
            if not EVERYTHING:
                break

    # Shuffle the dictionaries
    random.shuffle(songs_all_random)


    if EVERYTHING:
        counts = np.load('DATA/quantum_json_batches/counts_data.npy')
        valid_indexes = np.nonzero(counts)[0]
        tmp_songs = [] 

        for i in range(len(songs_all_random)-1):
            drawn_quantum_index = np.random.choice(valid_indexes)
            drawn_quantum_count = counts[drawn_quantum_index]

            if drawn_quantum_count > 8:
                #drawn_quantum_string = f"{drawn_quantum_index:024b}"
                #print(f"Randomly picked an existing item: {drawn_quantum_string}")
                #print(f"This item had a count of: {drawn_quantum_count}")
                tmp_songs.append(songs_all_random[i])
        songs_all_random = tmp_songs

    #print(f"{len(songs_all_random)} items in playlist")

    # --- PROCESS ONGOING ---
    # --- try and get as many "new" songs to be listened to ---
    if os.path.exists("LOG_LUFs.txt"):
        print(f"PROCESS ONGOING: {len(songs_all_random)} items in playlist")
        seen_filenames = []
        with open("LOG_LUFs.txt", "r", encoding="utf-8") as infile:
            for line in infile:
                filename = line.rstrip("\r\n").rsplit("/", 1)[-1]
                seen_filenames.append(filename)
        print(f" --- {len(seen_filenames)} items in seen_filenames")
        seen_filenames = list(dict.fromkeys(seen_filenames))
        print(f" --- {len(seen_filenames)} items in seen_filenames")

        tmp_songs = []
        for item in songs_all_random:
            if item["filename"] not in seen_filenames:
                tmp_songs.append(item)
        songs_all_random = tmp_songs[:]
        print(f"PROCESS ONGOING: {len(songs_all_random)} items in playlist")
    # --- PROCESS ONGOING ---

    #print(songs_all_random)
    #sys.exit()

    for i, song_data in enumerate(songs_all_random):
        if i == NUM_SESSIONS:
            print("End of playlist reached. Exiting playlist...")
            break  # <--- This immediately stops the 'for' loop

#        video_filenames_left, video_filenames_right = run_video_init()
        video_filenames_left, video_filenames_right = session_precalc_data[i]

        # Extract the values from our dictionary
        audio_file = song_data["filename"]
        playlist_type = song_data["type"]
        base = song_data["base_folder"]
    
        # Construct the path dynamically! 
        # Because the metadata travels with the file, no if/elif statements are needed.
        audio_path = f"{base}/{playlist_type}/{audio_file}"
    
        print(f"audio_path: {audio_path}")
        print(f"==================IIIIIIIIIII: {audio_manager.get_audio_len(audio_path)}")

        # Catch the return value from the function
        kill_playlist = play_video_fullscreen(video_filenames_left, video_filenames_right, audio_path, playlist_index=i, playlist_type=playlist_type)
        gc.collect()
        
        # Check if the user pressed 'x'
        if kill_playlist == True:
            print("Kill command received. Exiting playlist gracefully...")
            break  # <--- This immediately stops the 'for' loop

    hf8_seat.close()
    xbox_rumble_1.stop()
    xbox_rumble_2.stop()
    pygame.quit()
    sys.exit()
