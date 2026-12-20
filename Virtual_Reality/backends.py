import os
import time
import numpy as np
import pygame
import moderngl

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False

try:
    import openvr
    import openvr.error_code
    HAS_OPENVR = True
except ImportError:
    HAS_OPENVR = False

from capture import (
    VK_ESCAPE, VK_F2, GlobalHotkeyPoller,
    exclude_window_from_capture, get_cursor_uv,
    set_window_clickthrough, toggle_borderless_fullscreen,
)
from depth_worker import (
    DEPTH_QUALITY_PRESETS,
    estimate_scroll_dy_uv,
    estimate_scroll_dy_uv_gpu,
)
from gl_interop import CudaGlTextureCopier, HAS_CUDA_GL_INTEROP
from spatial_rig import (
    ANAGLYPH_WINDOW_SIZE,
    DEFAULT_DEPTH_STRENGTH_ANAGLYPH, DEFAULT_DEPTH_STRENGTH_VR,
    MIRROR_SIZE, SCREEN_HEIGHT_OFFSET_M,
    get_mirror_inv_proj, get_openvr_matrices,
)
from stereo_modes import (
    MIRROR_MODES, PALETTE_NAMES,
    DepthAnaglyphShader, DepthVRShader, DuboisCompositeShader, JointBilateralUpsampleShader,
)


def _make_bgra_texture(ctx, w, h):
    tex = ctx.texture((w, h), 4)
    tex.swizzle = "BGRA"
    tex.repeat_x = False
    tex.repeat_y = False
    tex.anisotropy = 8.0
    tex.write(np.zeros((h, w, 4), dtype=np.uint8))
    tex.build_mipmaps()
    tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
    return tex


def _upload_bgra_cpu(tex, frame):
    if not frame.flags["C_CONTIGUOUS"]:
        frame = np.ascontiguousarray(frame)
    tex.write(frame)
    tex.build_mipmaps()


def _make_depth_texture(ctx, w, h):
    tex = ctx.texture((w, h), 1, dtype="f2")
    tex.repeat_x = False
    tex.repeat_y = False
    tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    tex.write(np.full((h, w), 0.5, dtype=np.float16))
    return tex


def _make_copier(tex, label, enable_interop):
    if not enable_interop or not HAS_CUDA_GL_INTEROP:
        return None
    copier = CudaGlTextureCopier(tex, label=label)
    return copier if copier.active else None


def _sync_depth_pipeline(
    ctx, depth_worker, rig,
    frame, cap_event, frame_seq, frame_is_gpu,
    last_frame, last_seq, last_is_gpu,
    depth_tex, depth_copier, depth_w, depth_h,
    enable_interop,
):
    if depth_worker is None:
        return depth_tex, depth_copier, depth_w, depth_h, False, None

    depth_active = rig.is_depth_ai_active()
    depth_worker.set_enabled(depth_active)
    depth_worker.set_output_gpu(depth_copier is not None and depth_copier.active)
    depth_worker.set_preset(rig.depth_preset_idx)
    depth_worker.set_slice_mode(rig.depth_slice_mode)

    updated = False
    meta = None
    if depth_active:
        if frame is not None:
            if frame_is_gpu:
                depth_worker.submit_gpu_frame(frame, cap_event=None, frame_seq=frame_seq)
            else:
                depth_worker.submit_frame(frame, frame_seq)
        elif depth_worker.needs_initial_frame() and last_frame is not None:
            if last_is_gpu:
                depth_worker.submit_gpu_frame(last_frame, cap_event=None, frame_seq=last_seq)
            else:
                depth_worker.submit_frame(last_frame, last_seq)

        d_data, d_event, (dw, dh), meta, out_is_gpu = depth_worker.consume_latest()
        if d_data is not None:
            if (dw, dh) != (depth_w, depth_h):
                depth_w, depth_h = dw, dh
                if depth_copier is not None:
                    depth_copier.unregister()
                depth_tex.release()
                depth_tex = _make_depth_texture(ctx, depth_w, depth_h)
                depth_copier = _make_copier(depth_tex, "depth_tex", enable_interop)
                depth_worker.set_output_gpu(depth_copier is not None and depth_copier.active)

            if out_is_gpu:
                if d_event is not None:
                    torch.cuda.current_stream().wait_event(d_event)
                if depth_copier is not None and depth_copier.copy_from_tensor(d_data, depth_w * 2, depth_h):
                    updated = True
                else:
                    depth_tex.write(np.ascontiguousarray(d_data.half().cpu().numpy()))
                    updated = True
            else:
                depth_tex.write(np.ascontiguousarray(d_data))
                updated = True

    return depth_tex, depth_copier, depth_w, depth_h, updated, meta


def _compute_scroll_state(rig, latest_frame, latest_seq, latest_is_gpu, depth_meta):
    if not rig.stereo_enabled or not rig.scroll_comp_enabled or depth_meta is None:
        return 0.0, (0.0, 0.0, 0.0, 0.0)
    if depth_meta.get("layout_kind") != "masonry":
        return 0.0, (0.0, 0.0, 0.0, 0.0)
    bounds = depth_meta.get("feed_bounds_uv", (0.0, 0.0, 0.0, 0.0))
    if latest_frame is None or latest_seq == depth_meta.get("frame_seq"):
        return 0.0, bounds
    if latest_is_gpu:
        dy_uv = estimate_scroll_dy_uv_gpu(latest_frame, depth_meta)
    else:
        dy_uv = estimate_scroll_dy_uv(latest_frame, depth_meta)
    return dy_uv, bounds


def _format_depth_tag(depth_worker, rig):
    if depth_worker is None:
        return "DepthAI"
    if depth_worker.model_error:
        return "DepthAI(ERR)"
    if not depth_worker.model_ready:
        return f"DepthAI({depth_worker.engine_backend_label})"
    preset_name = DEPTH_QUALITY_PRESETS[rig.depth_preset_idx][0]
    if rig.depth_slice_mode == "full":
        scope = "Full"
    elif rig.depth_slice_mode == "crop":
        scope = "Crop" if depth_worker.last_layout_kind == "crop" else "CropFull"
    elif depth_worker.last_layout_kind == "masonry":
        scope = f"Masonry:{depth_worker.last_slice_count}"
    elif depth_worker.last_layout_kind == "crop":
        scope = "AutoCrop"
    else:
        scope = "FullAuto"
    eng = depth_worker.engine_backend_label
    return f"DepthAI[{scope}|{preset_name}|{eng}@{depth_worker.depth_fps:.0f}fps]"


def _format_zc_tag(screen_copier, depth_copier, gpu_cap_active):
    if gpu_cap_active and screen_copier is not None and depth_copier is not None:
        return "ZC:FULL"
    if depth_copier is not None:
        return "ZC:Depth"
    return "ZC:OFF"


def _format_pad_tag(rig):
    if not rig.enable_xbox:
        return "GAME(F3)"
    return "ON" if rig.pad.connected else "OFF"


# ==========================================
# BACKEND A: STEAMVR DEPTHAI THEATER
# ==========================================
class OpenVRBackend:
    def __init__(
        self, monitor_rect, rig, depth_worker=None,
        enable_gl_interop=True, lock_dashboard=False, log_pose=False
    ):
        if not HAS_OPENVR:
            raise RuntimeError("openvr package is not installed.")

        self.monitor_rect = monitor_rect
        self.rig = rig
        self.depth_worker = depth_worker
        self.enable_gl_interop = bool(enable_gl_interop)
        self.lock_dashboard = bool(lock_dashboard)
        self.log_pose = bool(log_pose)
        self._last_pose_log_t = 0.0
        self.rig.backend_kind = "vr"
        self.rig.depth_strength = DEFAULT_DEPTH_STRENGTH_VR

        self.vr_system = openvr.init(openvr.VRApplication_Scene)
        self.vr_compositor = openvr.VRCompositor()
        self.vr_overlay = openvr.VROverlay()
        self.last_dash_dismiss_t = 0.0
        self.auto_dismiss_until = time.perf_counter() + 10.0

        self._vr_settings = None
        self._saved_vr_bools = {}
        try:
            s = openvr.VRSettings()
            self._vr_settings = s
            for key in ("autoShowGameTheater", "startDashboardFromAppLaunch"):
                try:
                    prev = bool(s.getBool("dashboard", key))
                    self._saved_vr_bools[key] = prev
                    if prev:
                        s.setBool("dashboard", key, False)
                except Exception:
                    pass
            if hasattr(s, "sync"):
                s.sync()
        except Exception:
            pass

        self.vr_width, self.vr_height = self.vr_system.getRecommendedRenderTargetSize()
        print(f"SteamVR Target Per Eye: {self.vr_width}x{self.vr_height}")

        pygame.init()
        self.win_w, self.win_h = MIRROR_SIZE
        pygame.display.set_mode((self.win_w, self.win_h), pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE)
        self.hwnd = pygame.display.get_wm_info()["window"]
        exclude_window_from_capture(self.hwnd)

        self.ctx = moderngl.create_context()
        if HAS_TORCH and torch.cuda.is_available():
            torch.cuda.set_device(0)

        self.fullscreen = False
        self._saved_win_state = None

        self.left_fbo = self.ctx.framebuffer(color_attachments=[self.ctx.texture((self.vr_width, self.vr_height), 4)])
        self.right_fbo = self.ctx.framebuffer(color_attachments=[self.ctx.texture((self.vr_width, self.vr_height), 4)])

        self.openvr_left_tex = openvr.Texture_t()
        self.openvr_left_tex.handle = int(self.left_fbo.color_attachments[0].glo)
        self.openvr_left_tex.eType = openvr.TextureType_OpenGL
        self.openvr_left_tex.eColorSpace = openvr.ColorSpace_Gamma

        self.openvr_right_tex = openvr.Texture_t()
        self.openvr_right_tex.handle = int(self.right_fbo.color_attachments[0].glo)
        self.openvr_right_tex.eType = openvr.TextureType_OpenGL
        self.openvr_right_tex.eColorSpace = openvr.ColorSpace_Gamma

        self.left_inv_proj, self.left_eye_pos = get_openvr_matrices(self.vr_system, openvr.Eye_Left)
        self.right_inv_proj, self.right_eye_pos = get_openvr_matrices(self.vr_system, openvr.Eye_Right)
        self.mirror_inv_proj = get_mirror_inv_proj(65.0, self.win_w / float(self.win_h), 0.1, 100.0)

        self.mirror_left_fbo = None
        self.mirror_right_fbo = None
        self._ensure_mirror_fbos()

        _, _, mon_w, mon_h = monitor_rect
        self.tex_w, self.tex_h = mon_w, mon_h
        self.tex_screen = _make_bgra_texture(self.ctx, self.tex_w, self.tex_h)
        self.screen_copier = _make_copier(self.tex_screen, "tex_screen", self.enable_gl_interop)

        self.last_frame = None
        self.last_frame_seq = 0
        self.last_frame_is_gpu = False
        self.depth_meta = None
        self.scroll_dy_uv = 0.0
        self.feed_bounds_uv = (0.0, 0.0, 0.0, 0.0)

        self.depth_w, self.depth_h = 640, max(160, int(round(640 * mon_h / float(max(mon_w, 1)))))
        self.depth_tex = _make_depth_texture(self.ctx, self.depth_w, self.depth_h)
        self.depth_copier = _make_copier(self.depth_tex, "depth_tex", self.enable_gl_interop)

        self.depth_refined_tex = _make_depth_texture(self.ctx, self.tex_w, self.tex_h)
        self.depth_refined_fbo = self.ctx.framebuffer(color_attachments=[self.depth_refined_tex])
        self._force_jbu = True

        self.jbu_shader = JointBilateralUpsampleShader(self.ctx)
        self.vr_shader = DepthVRShader(self.ctx)
        self.dubois_shader = DuboisCompositeShader(self.ctx)

        print(
            f"GL-Interop: Screen={'CUDA->GL' if self.screen_copier else 'CPU'} | "
            f"Depth={'CUDA->GL' if self.depth_copier else 'CPU'}"
        )

        self.poses = []
        self.hmd_mat = np.eye(4, dtype=np.float32)
        self.hmd_pose_bytes = self.hmd_mat.T.tobytes()
        self.has_valid_hmd = False

        self._locked_hmd_mat = np.eye(4, dtype=np.float32)
        self._locked_hmd_mat[1, 3] = SCREEN_HEIGHT_OFFSET_M
        self._locked_hmd_bytes = self._locked_hmd_mat.T.tobytes()

        self._seat_pos = np.array([0.0, SCREEN_HEIGHT_OFFSET_M, 0.0], dtype=np.float32)
        self._has_seat_pos = False

        self._cleared_off_mirror = False
        self._gpu_cap_seen = False

    def _reallocate_screen(self, new_w, new_h):
        if self.screen_copier is not None:
            self.screen_copier.unregister()
        self.tex_screen.release()
        self.depth_refined_fbo.release()
        self.depth_refined_tex.release()

        self.tex_w, self.tex_h = new_w, new_h
        self.tex_screen = _make_bgra_texture(self.ctx, new_w, new_h)
        self.screen_copier = _make_copier(self.tex_screen, "tex_screen", self.enable_gl_interop)
        self.depth_refined_tex = _make_depth_texture(self.ctx, new_w, new_h)
        self.depth_refined_fbo = self.ctx.framebuffer(color_attachments=[self.depth_refined_tex])
        self._force_jbu = True

    def _ensure_mirror_fbos(self):
        if self.mirror_left_fbo is not None:
            if (self.mirror_left_fbo.width, self.mirror_left_fbo.height) == (self.win_w, self.win_h):
                return
            self.mirror_left_fbo.release()
            self.mirror_right_fbo.release()
        mw, mh = max(1, self.win_w), max(1, self.win_h)
        self.mirror_left_fbo = self.ctx.framebuffer(color_attachments=[self.ctx.texture((mw, mh), 4)])
        self.mirror_right_fbo = self.ctx.framebuffer(color_attachments=[self.ctx.texture((mw, mh), 4)])

    def effective_hmd_mat(self):
        if not self.rig.enable_hmd_tracking:
            return self._locked_hmd_mat
        if self.rig.seat_lock and self.has_valid_hmd:
            mat = self.hmd_mat.copy()
            if not self._has_seat_pos:
                self._seat_pos = self.hmd_mat[:3, 3].copy()
                self._has_seat_pos = True
            mat[:3, 3] = self._seat_pos
            return mat
        return self.hmd_mat

    def handle_resize(self, w, h):
        self.win_w, self.win_h = max(1, w), max(1, h)
        self.mirror_inv_proj = get_mirror_inv_proj(65.0, self.win_w / float(self.win_h), 0.1, 100.0)
        self._ensure_mirror_fbos()
        self._cleared_off_mirror = False

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        self._saved_win_state, (new_w, new_h) = toggle_borderless_fullscreen(
            self.hwnd, self.fullscreen, self.monitor_rect, self._saved_win_state, topmost=False
        )
        self.handle_resize(new_w, new_h)

    def toggle_hmd_lock(self):
        if not self.rig.enable_hmd_tracking:
            if self.has_valid_hmd:
                self._locked_hmd_mat = self.hmd_mat.copy()
                self._locked_hmd_bytes = self._locked_hmd_mat.T.tobytes()
            else:
                self._locked_hmd_mat = np.eye(4, dtype=np.float32)
                self._locked_hmd_mat[1, 3] = SCREEN_HEIGHT_OFFSET_M
                self._locked_hmd_bytes = self._locked_hmd_mat.T.tobytes()
        print(f"HMD 6-DOF Tracking: {'ON' if self.rig.enable_hmd_tracking else 'LOCKED (Frozen Matrix)'}")

    def toggle_seat_lock(self):
        self.rig.seat_lock = not self.rig.seat_lock
        if self.rig.seat_lock and self.has_valid_hmd:
            self._seat_pos = self.hmd_mat[:3, 3].copy()
            self._has_seat_pos = True
        print(f"3-DOF Seat Position Lock: {'ON (Rotation Only)' if self.rig.seat_lock else 'OFF (Full 6-DOF)'}")

    def toggle_dash_lock(self):
        self.lock_dashboard = not self.lock_dashboard
        print(f"SteamVR Dashboard Lock (Auto-Dismiss): {'ON' if self.lock_dashboard else 'OFF'}")

    def toggle_clickthrough(self):
        pass

    def poll_global_hotkeys(self):
        return None

    def render_frame(self, capturer, dt, now):
        should_dismiss = self.lock_dashboard or (now < self.auto_dismiss_until)
        if should_dismiss and (now - self.last_dash_dismiss_t) > 1.5:
            try:
                if self.vr_overlay.isDashboardVisible():
                    os.startfile("vrmonitor://debugcommands/system_dashboard_toggle")
                    self.last_dash_dismiss_t = now
            except Exception:
                pass

        frame, cap_event, frame_size, frame_seq, is_gpu = capturer.consume_latest()
        if frame is not None:
            self._gpu_cap_seen = is_gpu
            if frame_size != (self.tex_w, self.tex_h):
                self._reallocate_screen(frame_size[0], frame_size[1])

            if is_gpu:
                if cap_event is not None:
                    torch.cuda.current_stream().wait_event(cap_event)
                if self.screen_copier is not None and self.screen_copier.copy_from_tensor(
                    frame, self.tex_w * 4, self.tex_h
                ):
                    self.tex_screen.build_mipmaps()
                else:
                    _upload_bgra_cpu(self.tex_screen, frame.cpu().numpy())
            else:
                _upload_bgra_cpu(self.tex_screen, frame)

            self.last_frame = frame
            self.last_frame_seq = frame_seq
            self.last_frame_is_gpu = is_gpu

        (
            self.depth_tex, self.depth_copier, self.depth_w, self.depth_h, depth_updated, new_meta
        ) = _sync_depth_pipeline(
            self.ctx, self.depth_worker, self.rig,
            frame, cap_event, frame_seq, is_gpu,
            self.last_frame, self.last_frame_seq, self.last_frame_is_gpu,
            self.depth_tex, self.depth_copier, self.depth_w, self.depth_h,
            self.enable_gl_interop,
        )
        if new_meta is not None:
            self.depth_meta = new_meta

        if frame is not None or new_meta is not None or not self.rig.scroll_comp_enabled:
            self.scroll_dy_uv, self.feed_bounds_uv = _compute_scroll_state(
                self.rig, self.last_frame, self.last_frame_seq, self.last_frame_is_gpu, self.depth_meta
            )

        if depth_updated or self._force_jbu:
            self.depth_refined_fbo.use()
            self.ctx.viewport = (0, 0, self.tex_w, self.tex_h)
            self.jbu_shader.render(
                self.tex_screen, self.depth_tex, (self.depth_w, self.depth_h),
                scroll_dy_uv=self.scroll_dy_uv, feed_bounds=self.feed_bounds_uv
            )
            self._force_jbu = False

        if not self.rig.enable_hmd_tracking:
            eff_hmd_mat = self._locked_hmd_mat
            eff_hmd_bytes = self._locked_hmd_bytes
            eff_valid_hmd = False
        elif self.rig.seat_lock:
            eff_hmd_mat = self.effective_hmd_mat()
            eff_hmd_bytes = eff_hmd_mat.T.tobytes()
            eff_valid_hmd = self.has_valid_hmd
        else:
            eff_hmd_mat = self.hmd_mat
            eff_hmd_bytes = self.hmd_pose_bytes
            eff_valid_hmd = self.has_valid_hmd

        if self.log_pose and (now - self._last_pose_log_t) >= 1.0:
            self._last_pose_log_t = now
            hp = self.hmd_mat[:3, 3]
            h_pitch_deg = float(np.degrees(np.arcsin(np.clip(-self.hmd_mat[1, 2], -1.0, 1.0))))
            sa = self.rig.screen_anchor
            print(
                f"[Pose] hmd=({hp[0]:+.3f},{hp[1]:+.3f},{hp[2]:+.3f}) hmd_pitch={h_pitch_deg:+.1f}d | "
                f"anchor_y={sa[1]:+.3f} h_off={self.rig.screen_height_offset:+.3f} "
                f"scr_pitch={np.degrees(self.rig.screen_pitch):+.1f}d seat_lock={self.rig.seat_lock}"
            )

        state = self.rig.compute_render_state(dt, eff_hmd_mat, eff_valid_hmd)

        mon_left, mon_top, _, _ = self.monitor_rect
        cursor_uv, cursor_vis = get_cursor_uv(mon_left, mon_top, self.tex_w, self.tex_h)
        if not self.rig.show_cursor:
            cursor_vis = 0.0

        # PASS 1: LEFT VR EYE
        self.left_fbo.use()
        self.ctx.viewport = (0, 0, self.vr_width, self.vr_height)
        self.vr_shader.render(
            0, (self.vr_width, self.vr_height), self.left_inv_proj, self.left_eye_pos,
            eff_hmd_bytes, state, self.tex_screen, self.depth_refined_tex,
            (self.tex_w, self.tex_h), cursor_uv, cursor_vis, self.rig,
            scroll_dy_uv=self.scroll_dy_uv, feed_bounds=self.feed_bounds_uv
        )

        # PASS 2: RIGHT VR EYE
        self.right_fbo.use()
        self.ctx.viewport = (0, 0, self.vr_width, self.vr_height)
        self.vr_shader.render(
            1, (self.vr_width, self.vr_height), self.right_inv_proj, self.right_eye_pos,
            eff_hmd_bytes, state, self.tex_screen, self.depth_refined_tex,
            (self.tex_w, self.tex_h), cursor_uv, cursor_vis, self.rig,
            scroll_dy_uv=self.scroll_dy_uv, feed_bounds=self.feed_bounds_uv
        )

        try:
            self.vr_compositor.submit(openvr.Eye_Left, self.openvr_left_tex)
            self.vr_compositor.submit(openvr.Eye_Right, self.openvr_right_tex)
        except openvr.error_code.CompositorError_DoNotHaveFocus:
            pass

        # PASS 3: DESKTOP MIRROR
        mirror_mode = MIRROR_MODES[self.rig.mirror_mode_idx]
        if mirror_mode == "2D":
            self._cleared_off_mirror = False
            self.ctx.screen.use()
            self.ctx.viewport = (0, 0, self.win_w, self.win_h)
            self.vr_shader.render(
                0, (self.win_w, self.win_h), self.mirror_inv_proj, (0.0, 0.0, 0.0),
                eff_hmd_bytes, state, self.tex_screen, self.depth_refined_tex,
                (self.tex_w, self.tex_h), cursor_uv, cursor_vis, self.rig,
                scroll_dy_uv=self.scroll_dy_uv, feed_bounds=self.feed_bounds_uv
            )
            pygame.display.flip()
        elif mirror_mode == "Anaglyph":
            self._cleared_off_mirror = False
            self._ensure_mirror_fbos()
            half_ipd = 0.5 * self.rig.virtual_ipd

            self.mirror_left_fbo.use()
            self.ctx.viewport = (0, 0, self.win_w, self.win_h)
            self.vr_shader.render(
                0, (self.win_w, self.win_h), self.mirror_inv_proj, (-half_ipd, 0.0, 0.0),
                eff_hmd_bytes, state, self.tex_screen, self.depth_refined_tex,
                (self.tex_w, self.tex_h), cursor_uv, cursor_vis, self.rig,
                scroll_dy_uv=self.scroll_dy_uv, feed_bounds=self.feed_bounds_uv
            )

            self.mirror_right_fbo.use()
            self.ctx.viewport = (0, 0, self.win_w, self.win_h)
            self.vr_shader.render(
                1, (self.win_w, self.win_h), self.mirror_inv_proj, (half_ipd, 0.0, 0.0),
                eff_hmd_bytes, state, self.tex_screen, self.depth_refined_tex,
                (self.tex_w, self.tex_h), cursor_uv, cursor_vis, self.rig,
                scroll_dy_uv=self.scroll_dy_uv, feed_bounds=self.feed_bounds_uv
            )

            self.ctx.screen.use()
            self.ctx.viewport = (0, 0, self.win_w, self.win_h)
            self.dubois_shader.render(
                self.mirror_left_fbo.color_attachments[0],
                self.mirror_right_fbo.color_attachments[0],
                palette_idx=self.rig.palette_idx,
            )
            pygame.display.flip()
        elif not self._cleared_off_mirror:
            self.ctx.screen.use()
            self.ctx.viewport = (0, 0, self.win_w, self.win_h)
            self.ctx.clear(0.03, 0.03, 0.04, 1.0)
            pygame.display.flip()
            self._cleared_off_mirror = True

        self.poses, _ = self.vr_compositor.waitGetPoses(self.poses, None)
        hmd_pose = self.poses[openvr.k_unTrackedDeviceIndex_Hmd]
        if hmd_pose.bPoseIsValid:
            m = hmd_pose.mDeviceToAbsoluteTracking
            mat = np.eye(4, dtype=np.float32)
            for r in range(3):
                for c in range(4):
                    mat[r, c] = m[r][c]
            self.hmd_mat = mat
            self.hmd_pose_bytes = self.hmd_mat.T.tobytes()
            self.has_valid_hmd = True

    def get_status_caption(self, cap_fps=0.0):
        mode_name = _format_depth_tag(self.depth_worker, self.rig)
        zc_tag = _format_zc_tag(self.screen_copier, self.depth_copier, self._gpu_cap_seen)
        mirror_name = MIRROR_MODES[self.rig.mirror_mode_idx]
        swap_str = " [Swap]" if self.rig.swap_lr else ""
        scr_str = "ON" if self.rig.scroll_comp_enabled else "OFF"
        curve_str = f" | Curve:{self.rig.curve_angle_deg:.0f}°" if self.rig.curve_angle_deg >= 0.5 else ""
        seat_str = " | [F5] 3DOF" if self.rig.seat_lock else ""
        dash_str = " | [F4] DashLock:ON" if self.lock_dashboard else ""
        return (
            f"VR Theater | [D] 3D: {'ON' if self.rig.stereo_enabled else '2D'} | "
            f"{mode_name}{swap_str} | {zc_tag} | [V] ScrComp: {scr_str}{curve_str}{seat_str} | "
            f"Relief: {self.rig.depth_strength:.2f}m | [M] Mirror: {mirror_name} | "
            f"Cap: {cap_fps:.0f}fps | Pad: {_format_pad_tag(self.rig)}{dash_str}"
        )

    def shutdown(self):
        if self._vr_settings is not None:
            for key, prev in self._saved_vr_bools.items():
                try:
                    self._vr_settings.setBool("dashboard", key, prev)
                except Exception:
                    pass
            try:
                if hasattr(self._vr_settings, "sync"):
                    self._vr_settings.sync()
            except Exception:
                pass

        for copier in (self.screen_copier, self.depth_copier):
            if copier is not None:
                copier.unregister()
        for res in (
            self.tex_screen, self.depth_tex, self.depth_refined_fbo, self.depth_refined_tex,
            self.left_fbo, self.right_fbo, self.mirror_left_fbo, self.mirror_right_fbo
        ):
            if res is not None:
                try:
                    res.release()
                except Exception:
                    pass
        try:
            openvr.shutdown()
        except Exception:
            pass
        pygame.quit()


# ==========================================
# BACKEND B: SPATIAL DESKTOP-TO-ANAGLYPH OUTPUT (NO OPENVR)
# ==========================================
class DesktopAnaglyphBackend:
    def __init__(self, monitor_rect, rig, depth_worker=None, enable_gl_interop=True, **_kwargs):
        self.monitor_rect = monitor_rect
        self.rig = rig
        self.depth_worker = depth_worker
        self.enable_gl_interop = bool(enable_gl_interop)
        self.rig.backend_kind = "anaglyph"
        self.rig.depth_strength = DEFAULT_DEPTH_STRENGTH_ANAGLYPH

        _, _, mon_w, mon_h = monitor_rect
        self.win_w = min(ANAGLYPH_WINDOW_SIZE[0], max(640, mon_w - 80))
        self.win_h = min(ANAGLYPH_WINDOW_SIZE[1], max(360, mon_h - 80))

        pygame.init()
        flags = pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE
        try:
            pygame.display.set_mode((self.win_w, self.win_h), flags, vsync=1)
            self._vsync_active = True
        except TypeError:
            pygame.display.set_mode((self.win_w, self.win_h), flags)
            self._vsync_active = False

        self.hwnd = pygame.display.get_wm_info()["window"]
        exclude_window_from_capture(self.hwnd)

        self.ctx = moderngl.create_context()
        if HAS_TORCH and torch.cuda.is_available():
            torch.cuda.set_device(0)

        self.clock = pygame.time.Clock()
        self._fast_frames = 0
        self.hotkeys = GlobalHotkeyPoller()

        self.fullscreen = False
        self.clickthrough = False
        self._saved_win_state = None

        self.proj_bytes = get_mirror_inv_proj(65.0, self.win_w / float(self.win_h), 0.1, 100.0)

        self.tex_w, self.tex_h = mon_w, mon_h
        self.tex_screen = _make_bgra_texture(self.ctx, self.tex_w, self.tex_h)
        self.screen_copier = _make_copier(self.tex_screen, "tex_screen", self.enable_gl_interop)

        self.last_frame = None
        self.last_frame_seq = 0
        self.last_frame_is_gpu = False
        self.depth_meta = None
        self.scroll_dy_uv = 0.0
        self.feed_bounds_uv = (0.0, 0.0, 0.0, 0.0)

        self.depth_w, self.depth_h = 640, max(160, int(round(640 * mon_h / float(max(mon_w, 1)))))
        self.depth_tex = _make_depth_texture(self.ctx, self.depth_w, self.depth_h)
        self.depth_copier = _make_copier(self.depth_tex, "depth_tex", self.enable_gl_interop)

        self.depth_refined_tex = _make_depth_texture(self.ctx, self.tex_w, self.tex_h)
        self.depth_refined_fbo = self.ctx.framebuffer(color_attachments=[self.depth_refined_tex])
        self._force_jbu = True

        self.jbu_shader = JointBilateralUpsampleShader(self.ctx)
        self.shader = DepthAnaglyphShader(self.ctx)

        print(
            f"GL-Interop: Screen={'CUDA->GL' if self.screen_copier else 'CPU'} | "
            f"Depth={'CUDA->GL' if self.depth_copier else 'CPU'}"
        )

        self.hmd_mat = np.eye(4, dtype=np.float32)
        self.hmd_mat[1, 3] = SCREEN_HEIGHT_OFFSET_M
        self.hmd_pose_bytes = self.hmd_mat.T.tobytes()
        self.has_valid_hmd = False
        self._gpu_cap_seen = False

    def effective_hmd_mat(self):
        return self.hmd_mat

    def _reallocate_screen(self, new_w, new_h):
        if self.screen_copier is not None:
            self.screen_copier.unregister()
        self.tex_screen.release()
        self.depth_refined_fbo.release()
        self.depth_refined_tex.release()

        self.tex_w, self.tex_h = new_w, new_h
        self.tex_screen = _make_bgra_texture(self.ctx, new_w, new_h)
        self.screen_copier = _make_copier(self.tex_screen, "tex_screen", self.enable_gl_interop)
        self.depth_refined_tex = _make_depth_texture(self.ctx, new_w, new_h)
        self.depth_refined_fbo = self.ctx.framebuffer(color_attachments=[self.depth_refined_tex])
        self._force_jbu = True

    def handle_resize(self, w, h):
        self.win_w, self.win_h = max(1, w), max(1, h)
        self.proj_bytes = get_mirror_inv_proj(65.0, self.win_w / float(self.win_h), 0.1, 100.0)

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        self._saved_win_state, (new_w, new_h) = toggle_borderless_fullscreen(
            self.hwnd, self.fullscreen, self.monitor_rect, self._saved_win_state, topmost=self.clickthrough
        )
        self.handle_resize(new_w, new_h)

    def toggle_clickthrough(self):
        self.clickthrough = not self.clickthrough
        set_window_clickthrough(self.hwnd, self.clickthrough, topmost=True)
        self.hotkeys.sync(VK_F2)
        self.hotkeys.sync(VK_ESCAPE)
        msg = "ON (F2 to restore clicks, ESC to quit, Xbox works unfocused)" if self.clickthrough else "OFF"
        print(f"Click-through overlay: {msg}")

    def toggle_hmd_lock(self):
        pass

    def toggle_seat_lock(self):
        pass

    def toggle_dash_lock(self):
        pass

    def poll_global_hotkeys(self):
        if not self.clickthrough:
            return None
        if self.hotkeys.just_pressed(VK_ESCAPE):
            return "quit"
        if self.hotkeys.just_pressed(VK_F2):
            return "toggle_clickthrough"
        return None

    def render_frame(self, capturer, dt, now):
        frame, cap_event, frame_size, frame_seq, is_gpu = capturer.consume_latest()
        if frame is not None:
            self._gpu_cap_seen = is_gpu
            if frame_size != (self.tex_w, self.tex_h):
                self._reallocate_screen(frame_size[0], frame_size[1])

            if is_gpu:
                if cap_event is not None:
                    torch.cuda.current_stream().wait_event(cap_event)
                if self.screen_copier is not None and self.screen_copier.copy_from_tensor(
                    frame, self.tex_w * 4, self.tex_h
                ):
                    self.tex_screen.build_mipmaps()
                else:
                    _upload_bgra_cpu(self.tex_screen, frame.cpu().numpy())
            else:
                _upload_bgra_cpu(self.tex_screen, frame)

            self.last_frame = frame
            self.last_frame_seq = frame_seq
            self.last_frame_is_gpu = is_gpu

        (
            self.depth_tex, self.depth_copier, self.depth_w, self.depth_h, depth_updated, new_meta
        ) = _sync_depth_pipeline(
            self.ctx, self.depth_worker, self.rig,
            frame, cap_event, frame_seq, is_gpu,
            self.last_frame, self.last_frame_seq, self.last_frame_is_gpu,
            self.depth_tex, self.depth_copier, self.depth_w, self.depth_h,
            self.enable_gl_interop,
        )
        if new_meta is not None:
            self.depth_meta = new_meta

        if frame is not None or new_meta is not None or not self.rig.scroll_comp_enabled:
            self.scroll_dy_uv, self.feed_bounds_uv = _compute_scroll_state(
                self.rig, self.last_frame, self.last_frame_seq, self.last_frame_is_gpu, self.depth_meta
            )

        if depth_updated or self._force_jbu:
            self.depth_refined_fbo.use()
            self.ctx.viewport = (0, 0, self.tex_w, self.tex_h)
            self.jbu_shader.render(
                self.tex_screen, self.depth_tex, (self.depth_w, self.depth_h),
                scroll_dy_uv=self.scroll_dy_uv, feed_bounds=self.feed_bounds_uv
            )
            self._force_jbu = False

        state = self.rig.compute_render_state(dt, self.hmd_mat, self.has_valid_hmd)

        mon_left, mon_top, _, _ = self.monitor_rect
        cursor_uv, cursor_vis = get_cursor_uv(mon_left, mon_top, self.tex_w, self.tex_h)
        if not self.rig.show_cursor:
            cursor_vis = 0.0

        self.ctx.screen.use()
        self.ctx.viewport = (0, 0, self.win_w, self.win_h)
        self.shader.render(
            (self.win_w, self.win_h),
            self.proj_bytes,
            self.hmd_pose_bytes,
            state,
            self.tex_screen,
            self.depth_refined_tex,
            (self.tex_w, self.tex_h),
            cursor_uv,
            cursor_vis,
            self.rig,
            scroll_dy_uv=self.scroll_dy_uv,
            feed_bounds=self.feed_bounds_uv,
        )
        pygame.display.flip()

        if not self._vsync_active:
            self.clock.tick(60)
        else:
            if dt < 0.0025:
                self._fast_frames += 1
            else:
                self._fast_frames = 0
            if self._fast_frames > 10:
                self.clock.tick(60)

    def get_status_caption(self, cap_fps=0.0):
        src_name = _format_depth_tag(self.depth_worker, self.rig)
        zc_tag = _format_zc_tag(self.screen_copier, self.depth_copier, self._gpu_cap_seen)
        pal = PALETTE_NAMES[self.rig.palette_idx]
        swap_str = " [Swap]" if self.rig.swap_lr else ""
        scr_str = "ON" if self.rig.scroll_comp_enabled else "OFF"
        curve_str = f" | Curve:{self.rig.curve_angle_deg:.0f}°" if self.rig.curve_angle_deg >= 0.5 else ""
        overlay_str = " | OVERLAY(F2)" if self.clickthrough else ""
        return (
            f"Desktop Anaglyph 3D [{pal}] | [D/M] 3D: {'ON' if self.rig.stereo_enabled else '2D'} | "
            f"{src_name}{swap_str} | {zc_tag} | [V] ScrComp: {scr_str}{curve_str} | "
            f"Relief: {self.rig.depth_strength:.2f}m | Cap: {cap_fps:.0f}fps | "
            f"Pad: {_format_pad_tag(self.rig)}{overlay_str} | [F11] Full [F2] Overlay"
        )

    def shutdown(self):
        if self.clickthrough:
            try:
                set_window_clickthrough(self.hwnd, False, topmost=False)
            except Exception:
                pass
        for copier in (self.screen_copier, self.depth_copier):
            if copier is not None:
                copier.unregister()
        for res in (self.tex_screen, self.depth_tex, self.depth_refined_fbo, self.depth_refined_tex):
            if res is not None:
                try:
                    res.release()
                except Exception:
                    pass
        pygame.quit()