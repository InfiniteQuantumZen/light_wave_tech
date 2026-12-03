# multi_driver_pygame.py
import os
import sys
import math
import time
import struct
import ctypes
import multiprocessing as mp
from multiprocessing import shared_memory
import pygame
import moderngl

import shader_manager

TARGET_FPS = 48
TIMELINE_JSON_FILEPATH = "DATA/timelines/ALL_SHADERS_FINAL_TIMELINE_001.json"
FLASH_SHADER_PATH = "DATA/shaders/test/beat_flash.txt"
SYNC_FORMAT = "5d"  # (sim_time, sync0, sync1, sync2, running_flag)
SYNC_BYTES = struct.calcsize(SYNC_FORMAT)

USE_MOCK_AUDIO = True # Gives audio-reactive shaders mild movement instead of flat 0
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

def init_dpi_and_sdl():
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except AttributeError:
        pass
    # Prevent Windows from minimizing fullscreen windows when another monitor opens
    os.environ["SDL_VIDEO_MINIMIZE_ON_FOCUS_LOSS"] = "0"


def flash_worker(shm_name: str, monitor_idx: int, width: int, height: int):
    """Runs on a secondary physical monitor, synced to the main process's beat data."""
    init_dpi_and_sdl()
    pygame.init()

    flags = pygame.OPENGL | pygame.DOUBLEBUF | pygame.FULLSCREEN
    pygame.display.set_caption(f"Beat Flash - Display {monitor_idx}")
    pygame.display.set_mode((width, height), flags, display=monitor_idx, vsync=1)

    ctx = moderngl.create_context()
    prog, vao = shader_manager.load_shadertoy(ctx, FLASH_SHADER_PATH)

    if "iResolution" in prog:
        prog["iResolution"].value = (float(width), float(height), 1.0)

    shm = shared_memory.SharedMemory(name=shm_name)
    clock = pygame.time.Clock()

    try:
        while True:
            # Pump events so Windows doesn't mark the secondary window as Not Responding
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return

            sim_time, sync0, sync1, sync2, is_running = struct.unpack_from(SYNC_FORMAT, shm.buf, 0)
            if is_running < 0.5:
                break

            ctx.clear(0.0, 0.0, 0.0)
            if "iTime" in prog: prog["iTime"].value = sim_time
            if "iMusicSync0" in prog: prog["iMusicSync0"].value = sync0
            if "iMusicSync1" in prog: prog["iMusicSync1"].value = sync1
            if "iMusicSync2" in prog: prog["iMusicSync2"].value = sync2

            vao.render(moderngl.TRIANGLE_STRIP)
            pygame.display.flip()
            clock.tick(TARGET_FPS)
    finally:
        vao.release()
        prog.release()
        ctx.release()
        shm.close()
        pygame.quit()


def main():
    init_dpi_and_sdl()
    pygame.init()

    # Query all attached physical monitors: [(w0, h0), (w1, h1), (w2, h2), ...]
    desktop_sizes = pygame.display.get_desktop_sizes()
    print(f"Detected monitors: {desktop_sizes}")

    # Create centralized shared memory for beat/time sync
    shm = shared_memory.SharedMemory(create=True, size=SYNC_BYTES)
    struct.pack_into(SYNC_FORMAT, shm.buf, 0, 0.0, 0.0, 0.0, 0.0, 1.0)

    # Spawn a worker process for every external monitor (indices 1, 2, ...)
    workers = []
    for mon_idx in range(1, len(desktop_sizes)):
        w, h = desktop_sizes[mon_idx]
        p = mp.Process(target=flash_worker, args=(shm.name, mon_idx, w, h), daemon=True)
        p.start()
        workers.append(p)

    # Setup Primary Window (Monitor 0)
    main_w, main_h = desktop_sizes[0]
    flags = pygame.OPENGL | pygame.DOUBLEBUF | pygame.FULLSCREEN
    pygame.display.set_caption("Lightwave Tech - Main")
    pygame.display.set_mode((main_w, main_h), flags, display=0, vsync=1)

    main_ctx = moderngl.create_context()
    shader_cache = shader_manager.ShaderCache(main_ctx)
    timeline_manager = shader_manager.ShaderTimelineManager(
        main_ctx, main_w, main_h, TIMELINE_JSON_FILEPATH, shader_cache
    )

    clock = pygame.time.Clock()
    sim_time = 0.0
    last_perf = time.perf_counter()
    running = True

    try:
        while running:
            now_perf = time.perf_counter()
            sim_time += now_perf - last_perf
            last_perf = now_perf

            for event in pygame.event.get():
                if event.type == pygame.QUIT or (
                    event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_x)
                ):
                    running = False

            _, _, is_finished = timeline_manager.get_active_shader_state(sim_time)
            if is_finished:
                break

            # Centralized audio/beat calculation (single source of truth)
            audio_amp_top, audio_amp_bottom, audio_sync_data = get_mock_audio_inputs(sim_time)

            # Publish sync state to external monitors immediately
            struct.pack_into(
                SYNC_FORMAT, shm.buf, 0,
                sim_time,
                audio_sync_data["sync_value_1"],
                audio_sync_data["sync_value_2"],
                audio_sync_data["sync_value_3"],
                1.0
            )

            # Render main timeline shader on Monitor 0
            main_ctx.clear(0.0, 0.0, 0.0)
            timeline_manager.update(sim_time, audio_amp_top, audio_amp_bottom, audio_sync_data)
            pygame.display.flip()
            clock.tick(TARGET_FPS)

    finally:
        # Signal workers to exit cleanly
        struct.pack_into(SYNC_FORMAT, shm.buf, 0, sim_time, 0.0, 0.0, 0.0, 0.0)
        for p in workers:
            p.join(timeout=2.0)

        shader_cache.release_all()
        main_ctx.release()
        shm.close()
        shm.unlink()
        pygame.quit()


if __name__ == "__main__":
    mp.freeze_support()
    main()
