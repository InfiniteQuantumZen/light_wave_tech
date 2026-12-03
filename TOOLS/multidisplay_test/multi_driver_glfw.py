# multi_driver_glfw.py (conceptual core)
import time
import ctypes
import glfw
import moderngl
import shader_manager
from expr_shader_driver import get_mock_audio_inputs, TIMELINE_JSON_FILEPATH


def create_borderless_monitor_window(monitor, title, swap_interval):
    mode = glfw.get_video_mode(monitor)
    pos_x, pos_y = glfw.get_monitor_pos(monitor)
    w, h = mode.size.width, mode.size.height

    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.DECORATED, glfw.FALSE)
    glfw.window_hint(glfw.AUTO_ICONIFY, glfw.FALSE)

    win = glfw.create_window(w, h, title, None, None)
    glfw.set_window_pos(win, pos_x, pos_y)
    glfw.make_context_current(win)
    glfw.swap_interval(swap_interval)

    ctx = moderngl.create_context()
    return win, ctx, w, h


def main():
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except AttributeError:
        pass

    if not glfw.init():
        raise RuntimeError("Failed to initialize GLFW")

    monitors = glfw.get_monitors()

    # Primary window (Monitor 0) with VSync=1
    win0, ctx0, w0, h0 = create_borderless_monitor_window(monitors[0], "Main", swap_interval=1)
    shader_cache = shader_manager.ShaderCache(ctx0)
    timeline = shader_manager.ShaderTimelineManager(ctx0, w0, h0, TIMELINE_JSON_FILEPATH, shader_cache)

    # Secondary windows (Monitors 1, 2, ...) with VSync=0
    flash_windows = []
    for i, mon in enumerate(monitors[1:], start=1):
        w_ext, ctx_ext, w, h = create_borderless_monitor_window(mon, f"Flash {i}", swap_interval=0)
        prog, vao = shader_manager.load_shadertoy(ctx_ext, "shaders/beat_flash.txt")
        if "iResolution" in prog:
            prog["iResolution"].value = (float(w), float(h), 1.0)
        flash_windows.append((w_ext, ctx_ext, prog, vao))

    sim_time = 0.0
    last_perf = time.perf_counter()

    while not glfw.window_should_close(win0):
        glfw.poll_events()
        if glfw.get_key(win0, glfw.KEY_ESCAPE) == glfw.PRESS:
            break

        now = time.perf_counter()
        sim_time += now - last_perf
        last_perf = now

        _, _, finished = timeline.get_active_shader_state(sim_time)
        if finished:
            break

        amp_top, amp_bottom, sync = get_mock_audio_inputs(sim_time)

        # 1. Render Primary Window
        glfw.make_context_current(win0)
        ctx0.clear(0.0, 0.0, 0.0)
        timeline.update(sim_time, amp_top, amp_bottom, sync)
        glfw.swap_buffers(win0)

        # 2. Render Flash Windows with identical sync data
        for w_ext, ctx_ext, prog, vao in flash_windows:
            glfw.make_context_current(w_ext)
            ctx_ext.clear(0.0, 0.0, 0.0)
            if "iTime" in prog: prog["iTime"].value = sim_time
            if "iMusicSync0" in prog: prog["iMusicSync0"].value = sync["sync_value_1"]
            if "iMusicSync1" in prog: prog["iMusicSync1"].value = sync["sync_value_2"]
            if "iMusicSync2" in prog: prog["iMusicSync2"].value = sync["sync_value_3"]
            vao.render(moderngl.TRIANGLE_STRIP)
            glfw.swap_buffers(w_ext)

    glfw.terminate()
