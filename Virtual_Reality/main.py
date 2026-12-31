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
    print("  [B] Toggle Audio-Reactive Beat Zoom & Outer Aura")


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

    parser.add_argument("--xbox-slot", type=int, choices=[0, 1, 2, 3], default=None,
                        help="Pin VR controls to a specific XInput controller slot (e.g. 1)")
    parser.add_argument("--audio-sync", action="store_true",
                        help="Enable SSE beat zoom + outer glow aura from mini audio player")
    parser.add_argument("--audio-host", default="127.0.0.1")
    parser.add_argument("--audio-port", type=int, default=8765)
    parser.add_argument("--aura-zoom", type=float, default=0.035)
    parser.add_argument("--aura-width", type=float, default=0.38)
    parser.add_argument("--aura-intensity", type=float, default=1.15)
    parser.add_argument("--aura-falloff", type=float, default=2.2)
    parser.add_argument("--aura-ambilight", type=float, default=0.45)
    parser.add_argument("--aura-base", type=float, default=0.0)


    parser.add_argument("--system-audio", action="store_true",
                        help="Enable WASAPI loopback system audio sync (HTML-style gated detector)")
    parser.add_argument("--audio-device", default=None,
                        help="Loopback device index or name substring for --system-audio")
    parser.add_argument("--audio-list-devices", action="store_true",
                        help="List available WASAPI loopback devices and exit")
    parser.add_argument("--audio-gate", type=float, default=0.96,
                        help="Gated transient threshold for --system-audio (HTML default: 0.96)")
    parser.add_argument("--audio-sens", type=float, default=3.00,
                        help="Sensitivity for --system-audio (HTML test_2 default: 3.00)")
    parser.add_argument("--audio-analysis-fps", type=float, default=72.0,
                        help="FFT/detector hop rate in Hz for --system-audio (HTML default: 72)")
    parser.add_argument("--audio-peak-init", type=float, default=None,
                        help="Initial peak floor override (e.g. 0.35 for quieter YouTube videos)")
    parser.add_argument("--audio-gain", type=float, default=1.0,
                        help="Manual pre-FFT gain multiplier for --system-audio")
    parser.add_argument("--audio-max-gain", type=float, default=64.0,
                        help="Max automatic gain (AGC) boost for quiet endpoints like PSVR2")
    parser.add_argument("--audio-no-agc", action="store_true",
                        help="Disable pre-FFT auto-gain (use raw levels + --audio-gain only)")
    parser.add_argument("--audio-debug", action="store_true",
                        help="Print live WASAPI level, gain, band ratios, and hit counts")

    args = parser.parse_args()

    if args.audio_list_devices:
        from audio_sync import list_wasapi_loopback_devices
        list_wasapi_loopback_devices()
        sys.exit(0)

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

    if args.system_audio:
        from audio_sync import SystemAudioSyncClient
        audio_sync = SystemAudioSyncClient(
            device=args.audio_device,
            gate_threshold=args.audio_gate,
            sensitivity=args.audio_sens,
            analysis_fps=args.audio_analysis_fps,
            peak_init=args.audio_peak_init,
            input_gain=args.audio_gain,
            agc_enabled=not args.audio_no_agc,
            max_gain=args.audio_max_gain,
            debug=args.audio_debug,
        )
    else:
        from audio_sync import AudioSyncClient
        audio_sync = AudioSyncClient(host=args.audio_host, port=args.audio_port)

    rig = VirtualScreenRig(
        enable_xbox=not args.no_xbox,
        curve_angle_deg=args.curve_deg,
        xbox_slot=args.xbox_slot,
        audio_sync=audio_sync,
        audio_sync_enabled=bool(args.audio_sync or args.system_audio),
    )

    rig.audio_zoom_strength = max(0.0, float(args.aura_zoom))
    rig.audio_aura_width_m = max(0.0, float(args.aura_width))
    rig.audio_aura_intensity = max(0.0, float(args.aura_intensity))
    rig.audio_aura_falloff = max(0.2, float(args.aura_falloff))
    rig.audio_aura_ambilight = max(0.0, min(1.0, float(args.aura_ambilight)))
    rig.audio_aura_base = max(0.0, float(args.aura_base))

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
        audio_sync.stop()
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
        audio_sync.stop()


if __name__ == "__main__":
    main()