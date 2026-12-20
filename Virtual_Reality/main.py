import argparse
import sys
import time
import pygame

from backends import DesktopAnaglyphBackend, HAS_OPENVR, OpenVRBackend
from capture import DesktopCapturer, USING_RAPIDSHOT, enable_per_monitor_dpi, get_monitor_rect
from depth_worker import DEFAULT_DEPTH_MODEL_PATH, DepthWorker
from spatial_rig import MONITOR_INDEX, VirtualScreenRig
from trt_depth import DEFAULT_TRT_CACHE_DIR


def _print_controls(backend_kind):
    print("Controls:")
    print("  [D]             Toggle DepthAI 3D vs 2D")
    print("  [V]             Toggle Phase 3 Scroll-Delta Depth Reprojection")
    print("  [9 / 0]         Decrease / Increase Screen Curve Angle (0..140 deg)")
    if backend_kind == "vr":
        print("  [G]             Toggle Mirror Palette (Red/Cyan <-> Green/Magenta)")
        print("  [M]             Cycle Mirror (2D / Anaglyph 3D / Off)")
        print("  [P]             Toggle HMD Faux Parallax")
        print("  [L]             Lock / Unlock HMD 6-DOF Pose")
        print("  [F4]            Toggle SteamVR Dashboard Auto-Dismiss Lock")
        print("  [F5]            Toggle 3-DOF Seated Position Lock (Rotation Only)")
    else:
        print("  [G]             Toggle Palette (Red/Cyan <-> Green/Magenta)")
        print("  [M]             Toggle Anaglyph 3D vs 2D")
        print("  [F11] / [F]     Toggle Borderless Fullscreen")
        print("  [F2]  / [O]     Toggle Click-Through Overlay (WDA_EXCLUDEFROMCAPTURE)")
    print("  [F3]            Toggle Xbox Controller Rig Control (Game Passthrough)")
    print("  [[ / ]] / DPad  Adjust DepthAI Relief Strength")
    print("  [, / .] / DPadU Adjust Stereo Convergence (push/pull depth plane)")
    print("  [K] / [PadBACK] Cycle Slicing: Auto (Masonry+Crop) -> Crop -> Full")
    print("  [J] / [Pad L3]  Cycle DepthAI Quality Preset (Fast / Balanced / Ultra)")
    print("  [S]             Swap Left / Right Channels")
    print("  [H] / [Pad B]   Toggle Hologram Float & Sway")
    print("  [T] / [Pad X]   Toggle Wall / Floor / Ceiling Tilt")
    print("  [F1] / [Pad A]  Recenter Virtual Screen")
    print("  [R] / [START]   Reset Screen Pose & Convergence (Keeps Startup Curve)")
    print("  [C]             Toggle Cursor | [+/-] / [LB/RB] Width | [ESC] Quit")


def create_backend(
    mode, monitor_rect, rig, depth_worker,
    enable_gl_interop=True, lock_dashboard=False, log_pose=False
):
    if mode == "vr":
        return OpenVRBackend(
            monitor_rect, rig, depth_worker=depth_worker,
            enable_gl_interop=enable_gl_interop, lock_dashboard=lock_dashboard, log_pose=log_pose
        )
    if mode == "anaglyph":
        return DesktopAnaglyphBackend(
            monitor_rect, rig, depth_worker=depth_worker, enable_gl_interop=enable_gl_interop
        )

    if HAS_OPENVR:
        try:
            return OpenVRBackend(
                monitor_rect, rig, depth_worker=depth_worker,
                enable_gl_interop=enable_gl_interop, lock_dashboard=lock_dashboard, log_pose=log_pose
            )
        except Exception as e:
            print(f"SteamVR unavailable ({e}); launching Desktop Anaglyph 3D mode.")
    else:
        print("openvr not installed; launching Desktop Anaglyph 3D mode.")
    return DesktopAnaglyphBackend(
        monitor_rect, rig, depth_worker=depth_worker, enable_gl_interop=enable_gl_interop
    )


def main():
    parser = argparse.ArgumentParser(description="Spatial VR & Desktop Anaglyph 3D Theater (v2 Zero-Copy DepthAI + TRT)")
    parser.add_argument("--backend", choices=["auto", "vr", "anaglyph"], default="auto")
    parser.add_argument("--monitor", type=int, default=MONITOR_INDEX, help="Monitor index to capture")
    parser.add_argument("--capture-backend", choices=["dxgi", "wgc"], default="dxgi")
    parser.add_argument("--depth-model", default=DEFAULT_DEPTH_MODEL_PATH, help="Local path or HF model ID")
    parser.add_argument("--depth-engine", choices=["auto", "trt", "pytorch"], default="auto")
    parser.add_argument("--trt-cache-dir", default=DEFAULT_TRT_CACHE_DIR, help="Directory for ONNX/TensorRT cache")
    parser.add_argument("--depth-slice", choices=["masonry", "crop", "full"], default="masonry")
    parser.add_argument("--depth-preset", choices=["fast", "balanced", "ultra"], default="balanced")
    parser.add_argument(
        "--max-depth-fps",
        type=float,
        default=45.0,
        help="Cap DepthAI FPS to protect SteamVR frame pacing on RTX 3060 (0 = uncapped)",
    )
    parser.add_argument( 
        "--curve-deg",
        type=float,
        default=100.0,
        help="Horizontal screen curve wrap angle in degrees (0 = flat, try 40..75 for 21:9)",
    )
    parser.add_argument(
        "--no-xbox", "--no-gamepad",
        dest="no_xbox",
        action="store_true",
        help="Disable Xbox controller polling in this app (clean game passthrough)",
    )
    parser.add_argument(
        "--no-dashboard",
        action="store_true",
        help="Continuously dismiss SteamVR dashboard popups during session",
    )
    parser.add_argument(
        "--seat-lock",
        action="store_true",
        help="3-DOF mode: lock HMD XYZ position while keeping full rotation tracking",
    )
    parser.add_argument(
        "--log-pose",
        action="store_true",
        help="Print HMD & screen pose once per second to diagnose tracking drift",
    )
    parser.add_argument("--no-preload-depth", action="store_true", help="Delay loading Depth Anything V2")
    parser.add_argument("--no-gpu-capture", action="store_true", help="Force CPU capture path (debug/compare)")
    parser.add_argument("--no-gl-interop", action="store_true", help="Force CPU GL uploads (debug/compare)")
    args = parser.parse_args()

    enable_per_monitor_dpi()
    monitor_rect = get_monitor_rect(args.monitor)
    _, _, mon_w, mon_h = monitor_rect
    cap_lib = "rapidshot" if USING_RAPIDSHOT else "dxcam"
    print(f"Monitor[{args.monitor}]: {mon_w}x{mon_h} | Capture: {cap_lib} ({args.capture_backend}, Full Frame)")

    preset_map = {"fast": 0, "balanced": 1, "ultra": 2}
    preset_idx = preset_map[args.depth_preset]

    depth_worker = DepthWorker(
        model_path=args.depth_model,
        preset_idx=preset_idx,
        slice_mode=args.depth_slice,
        max_depth_fps=args.max_depth_fps,
        preload=not args.no_preload_depth,
        engine_mode=args.depth_engine,
        trt_cache_dir=args.trt_cache_dir,
        initial_frame_hw=(mon_w, mon_h),
    )

    capturer = DesktopCapturer(
        args.monitor,
        capture_backend=args.capture_backend,
        prefer_gpu=not args.no_gpu_capture,
        fallback_wh=(mon_w, mon_h),
    )
    capturer.ready_event.wait(timeout=2.0)

    rig = VirtualScreenRig(enable_xbox=not args.no_xbox, curve_angle_deg=args.curve_deg)
    rig.depth_preset_idx = preset_idx
    rig.depth_slice_mode = args.depth_slice
    rig.seat_lock = bool(args.seat_lock)

    try:
        backend = create_backend(
            args.backend,
            monitor_rect,
            rig,
            depth_worker,
            enable_gl_interop=not args.no_gl_interop,
            lock_dashboard=args.no_dashboard,
            log_pose=args.log_pose,
        )
    except Exception as e:
        print(f"Failed to initialize backend '{args.backend}': {e}")
        depth_worker.stop()
        capturer.stop()
        sys.exit(1)

    _print_controls(rig.backend_kind)

    running = True
    last_title_t = 0.0
    prev_loop_t = time.perf_counter()

    try:
        while running:
            now = time.perf_counter()
            dt = min(max(now - prev_loop_t, 1e-4), 0.05)
            prev_loop_t = now

            eff_hmd = backend.effective_hmd_mat()

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.VIDEORESIZE:
                    backend.handle_resize(event.w, event.h)
                elif event.type == pygame.KEYDOWN:
                    action = rig.handle_keydown(event.key, eff_hmd, backend.has_valid_hmd)
                    if action == "quit":
                        running = False
                    elif action == "toggle_fullscreen":
                        backend.toggle_fullscreen()
                    elif action == "toggle_clickthrough":
                        backend.toggle_clickthrough()
                    elif action == "toggle_hmd_lock":
                        backend.toggle_hmd_lock()
                    elif action == "toggle_seat_lock":
                        backend.toggle_seat_lock()
                    elif action == "toggle_dash_lock":
                        backend.toggle_dash_lock()

            global_action = backend.poll_global_hotkeys()
            if global_action == "quit":
                running = False
            elif global_action == "toggle_clickthrough":
                backend.toggle_clickthrough()

            rig.update_xbox(dt, eff_hmd, backend.has_valid_hmd)
            backend.render_frame(capturer, dt, now)

            if now - last_title_t > 0.5:
                pygame.display.set_caption(backend.get_status_caption(capturer.capture_fps))
                last_title_t = now
    finally:
        depth_worker.stop()
        capturer.stop()
        backend.shutdown()


if __name__ == "__main__":
    main()