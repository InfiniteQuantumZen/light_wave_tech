import os
import sys
import gc
import re
import json
import time
import math
import ctypes
import pygame
import moderngl
from PIL import Image

import shader_manager

# ==============================================================================
# CONFIGURATION
# ==============================================================================
SCREEN_WIDTH = 3440
SCREEN_HEIGHT = 1440
TARGET_FPS = 48

SCREENSHOT_DIR = "screenshots"
SCREENSHOT_AT_SECONDS = 10.0     # Capture ~10s into each shader
TIME_SCALE = 20.0                 # >1.0 speeds up shader iTime progression (e.g. 2.0 = 2x speed)
SKIP_EXISTING_SCREENSHOTS = True
USE_MOCK_AUDIO = True            # Gives audio-reactive shaders mild movement instead of flat 0

# Timeline / ShaderManager inputs
TIMELINE_JSON_FILEPATH = "DATA/timelines/ALL_SHADERS_FINAL_TIMELINE_001.json"

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

def sanitize_filename(name: str) -> str:
    base = os.path.splitext(os.path.basename(name))[0]
    return re.sub(r'[\\/*?:"<>|]+', "_", base).strip()

def save_opengl_screenshot(ctx: moderngl.Context, width: int, height: int, output_path: str):
    """Reads directly from the default OpenGL framebuffer (VRAM) and saves to PNG."""
    raw_bytes = ctx.screen.read(components=3, alignment=1)
    img = Image.frombytes("RGB", (width, height), raw_bytes)
    img = img.transpose(Image.FLIP_TOP_BOTTOM)
    img.save(output_path, 'JPEG', quality=95)

def get_mock_audio_inputs(t: float):
    """Provides gentle synthetic audio values so audio-reactive shaders don't render black."""
    if not USE_MOCK_AUDIO:
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), {
            "sync_value_1": 0.0,
            "sync_value_2": 0.0,
            "sync_value_3": 0.0,
        }

    bass = 0.45 + 0.35 * abs(math.sin(t * 2.2))
    snare = 0.40 + 0.35 * abs(math.sin(t * 3.1 + 1.0))
    hihat = 0.35 + 0.35 * abs(math.sin(t * 5.3 + 2.0))

    audio_amp_top = (bass * 60.0, snare * 60.0, hihat * 60.0)
    audio_amp_bottom = (bass * 35.0, snare * 35.0, hihat * 35.0)
    audio_sync_data = {
        "sync_value_1": bass,
        "sync_value_2": snare,
        "sync_value_3": hihat,
    }
    return audio_amp_top, audio_amp_bottom, audio_sync_data

def run_shaders(main_ctx: moderngl.Context) -> bool:
    """
    Runs ShaderTimelineManager and captures
    a screenshot at SCREENSHOT_AT_SECONDS into each shader.
    Returns True if user requested abort (ESC / X / Window Close).
    """
    shader_cache = shader_manager.ShaderCache(main_ctx)

    timeline_manager = shader_manager.ShaderTimelineManager(
        main_ctx,
        SCREEN_WIDTH,
        SCREEN_HEIGHT,
        TIMELINE_JSON_FILEPATH,
        shader_cache
    )

    clock = pygame.time.Clock()
    sim_time = 0.0
    last_perf = time.perf_counter()

    captured_shaders = set()
    active_shader_name = None
    active_shader_start_time = 0.0

    running = True
    aborted = False

    try:
        while running:
            now_perf = time.perf_counter()
            dt = (now_perf - last_perf) * TIME_SCALE
            last_perf = now_perf
            sim_time += dt

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    aborted = True
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_x):
                        aborted = True
                        running = False

            if not running:
                break

            # ------------------------------------------------------------------
            # Query active shader & timeline completion from ShaderTimelineManager
            # ------------------------------------------------------------------
            shader_name, shader_elapsed, is_finished = timeline_manager.get_active_shader_state(sim_time)

            if is_finished:
                print(f"Timeline finished at t={sim_time:.2f}s.")
                break

            # Render shader pipeline
            main_ctx.clear(0.0, 0.0, 0.0)
            audio_amp_top, audio_amp_bottom, audio_sync_data = get_mock_audio_inputs(sim_time)

            timeline_manager.update(
                current_time=sim_time,
                audio_amp_top=audio_amp_top,
                audio_amp_bottom=audio_amp_bottom,
                audio_sync_data=audio_sync_data
            )

            # Capture screenshot once shader has run for SCREENSHOT_AT_SECONDS
            if shader_name and shader_elapsed >= SCREENSHOT_AT_SECONDS and shader_name not in captured_shaders:
                safe_name = sanitize_filename(shader_name)
                out_path = os.path.join(SCREENSHOT_DIR, f"{safe_name}.jpg")

                if SKIP_EXISTING_SCREENSHOTS and os.path.exists(out_path):
                    print(f"[SKIP] Already exists: {out_path}")
                else:
                    save_opengl_screenshot(main_ctx, SCREEN_WIDTH, SCREEN_HEIGHT, out_path)
                    print(f"[CAPTURED] {out_path} (shader_elapsed={shader_elapsed:.2f}s)")

                captured_shaders.add(shader_name)

            pygame.display.flip()
            clock.tick(TARGET_FPS)

    finally:
        # Free all cached shader programs & textures
        shader_cache.release_all()
        del timeline_manager
        gc.collect()

    return aborted

def main():
    os.makedirs(SCREENSHOT_DIR, exist_ok=True)

    # Tell Windows to ignore DPI scaling so 3440x1440 is exact
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except AttributeError:
        pass

    # Init OpenGL Display (exact same parameters as original)
    pygame.init()
    flags = pygame.OPENGL | pygame.DOUBLEBUF | pygame.FULLSCREEN
    pygame.display.set_caption("Lightwave Tech - Shader Screenshotter")
    pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT), flags, vsync=1)

    main_ctx = moderngl.create_context()

    try:
       aborted = run_shaders(main_ctx=main_ctx)
       if aborted:
           print("Abort signal received. Stopping.")
    finally:
        main_ctx.release()
        pygame.display.quit()
        pygame.quit()


if __name__ == "__main__":
    main()


