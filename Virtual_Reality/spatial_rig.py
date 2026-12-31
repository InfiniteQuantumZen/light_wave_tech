import numpy as np
import pygame

# Toggle active HMD-driven faux-parallax vs. frozen HMD matrix
ENABLE_HMD_FAUX_PARALLAX = True  # [P] Disable continuous head-lean/turn/Z UV smearing
ENABLE_HMD_TRACKING = True       # [L] Set False to freeze HMD pose matrix completely

try:
    from xbox_vr_controls import XboxController
except ImportError:
    class XboxController:
        connected = False
        _buttons = 0
        _prev_buttons = 0
        rx = ry = lx = ly = lt = rt = 0.0
        def __init__(self, controller_id=None): pass
        def update(self): pass
        def pressed(self, _name): return False
        def held(self, _name): return False

# ==========================================
# CONFIGURATION
# ==========================================
MONITOR_INDEX = 0
SCREEN_DISTANCE_M = 2.0
SCREEN_WIDTH_M = 3.10
SCREEN_HEIGHT_OFFSET_M = 1.45
MIRROR_SIZE = (960, 402)
ANAGLYPH_WINDOW_SIZE = (1280, 720)

# Guardrailed HMD-driven parallax boost
HEAD_LEAN_PARALLAX = 0.30
HEAD_TURN_PARALLAX = 0.12
HEAD_Z_FORWARD_BOOST = 0.75
HEAD_Z_BACK_REDUCE = 0.45
HEAD_Z_RELIEF_BOOST = 0.25

# Hologram / Aliveness mode ([B] on Xbox, [H] on keyboard)
HOLO_YAW_DEG = 3.5
HOLO_PITCH_DEG = 2.2
HOLO_SWAY_M = 0.035
HOLO_BOB_M = 0.025
HOLO_PARALLAX = 0.16
HOLO_SPEED = 0.75

DEFAULT_CONVERGENCE = 0.0
MAX_CONVERGENCE = 0.035
DEFAULT_DEPTH_STRENGTH_VR = 0.24
DEFAULT_DEPTH_STRENGTH_ANAGLYPH = 0.65
MAX_DEPTH_STRENGTH_VR = 0.75
MAX_DEPTH_STRENGTH_ANAGLYPH = 1.60
DEFAULT_VIRTUAL_IPD = 0.064


# ==========================================
# VR & VIRTUAL SCREEN MATH HELPERS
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
    proj[0, 0] = f / max(aspect, 1e-4)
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
        up = hmd_mat_row_major[:3, 1]
        sign = 1.0 if fwd[1] < 0.0 else -1.0
        up_xz = np.array([sign * up[0], 0.0, sign * up[2]], dtype=np.float32)
        up_norm = np.linalg.norm(up_xz)
        fwd_xz = np.array([0.0, 0.0, -1.0], dtype=np.float32) if up_norm < 1e-4 else (up_xz / up_norm)
    else:
        fwd_xz = fwd_xz / norm
    yaw = float(np.arctan2(-fwd_xz[0], -fwd_xz[2]))
    return pos, fwd_xz, yaw


def _safe_held(pad, name):
    try:
        return bool(pad.held(name))
    except Exception:
        return False


def _safe_pressed(pad, name):
    try:
        return bool(pad.pressed(name))
    except Exception:
        return False


# ==========================================
# VIRTUAL SCREEN RIG (SHARED BY VR & ANAGLYPH)
# ==========================================
class VirtualScreenRig:
    def __init__(self, backend_kind="vr", enable_xbox=True, curve_angle_deg=0.0, xbox_slot=None, audio_sync=None, audio_sync_enabled=False):
        self.backend_kind = backend_kind
        self.pad = XboxController(controller_id=xbox_slot)
        self.enable_xbox = bool(enable_xbox)

        self.enable_hmd_faux_parallax = ENABLE_HMD_FAUX_PARALLAX
        self.enable_hmd_tracking = ENABLE_HMD_TRACKING
        self.seat_lock = False  # [F5] Lock HMD XYZ position while keeping full head rotation

        clamped_curve = max(0.0, min(140.0, float(curve_angle_deg)))
        self.default_curve_angle_deg = clamped_curve
        self.curve_angle_deg = clamped_curve

        self.screen_dist = SCREEN_DISTANCE_M
        self.screen_width = SCREEN_WIDTH_M
        self.screen_height_offset = 0.0
        self.screen_side_offset = 0.0
        self.screen_pitch = 0.0
        self.screen_yaw_offset = 0.0

        self.screen_anchor = np.array([0.0, SCREEN_HEIGHT_OFFSET_M, 0.0], dtype=np.float32)
        self.screen_fwd_xz = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        self.screen_yaw = 0.0
        self.neutral_hmd_pos = None

        self.holo_enabled = False
        self.holo_blend = 0.0
        self.holo_time = 0.0

        self.stereo_enabled = True
        self.swap_lr = False
        self.palette_idx = 0       # 0=Red/Cyan, 1=Green/Magenta

        self.convergence = DEFAULT_CONVERGENCE
        self.depth_strength = (
            DEFAULT_DEPTH_STRENGTH_VR if backend_kind == "vr" else DEFAULT_DEPTH_STRENGTH_ANAGLYPH
        )
        self.depth_preset_idx = 1          # 0=Fast, 1=Balanced, 2=Ultra
        self.depth_slice_mode = "masonry"  # "masonry" | "full"

        self.virtual_ipd = DEFAULT_VIRTUAL_IPD
        self.mirror_mode_idx = 1  # VR Mirror: 0="2D", 1="Anaglyph", 2="Off"
        self.show_cursor = True
        self.scroll_comp_enabled = True

        self.audio_sync = audio_sync
        self.audio_sync_enabled = bool(audio_sync_enabled)
        self.audio_zoom_strength = 0.035      # Max +3.5% scale pulse on kick
        self.audio_aura_width_m = 0.38        # Outer glow thickness in meters
        self.audio_aura_base = 0.0            # Resting glow when silent (0 = black void)
        self.audio_aura_intensity = 1.15      # Flash brightness multiplier
        self.audio_aura_falloff = 2.2         # Higher = tighter rim glow
        self.audio_aura_ambilight = 0.45      # 0 = pure band colors, 1 = blurred screen edge
        self.audio_aura_bass = (0.15, 0.55, 1.00)
        self.audio_aura_snare = (0.70, 0.30, 1.00)
        self.audio_aura_hihat = (0.20, 0.95, 1.00)

    def set_xbox_enabled(self, enabled):
        self.enable_xbox = bool(enabled)
        if not self.enable_xbox:
            self.pad.connected = False
            self.pad._buttons = 0
            self.pad._prev_buttons = 0
            self.pad.lx = self.pad.ly = self.pad.rx = self.pad.ry = 0.0
            self.pad.lt = self.pad.rt = 0.0
        else:
            self.pad.update()
            self.pad.update()
        print(f"Xbox VR Rig Control: {'ENABLED' if self.enable_xbox else 'DISABLED (Game Passthrough)'}")

    def is_depth_ai_active(self):
        return self.stereo_enabled

    def recenter(self, hmd_mat, has_valid_hmd):
        if has_valid_hmd:
            self.screen_anchor, self.screen_fwd_xz, self.screen_yaw = get_hmd_anchor(hmd_mat)
            self.neutral_hmd_pos = hmd_mat[:3, 3].copy()

    def reset_pose(self, hmd_mat, has_valid_hmd):
        self.screen_dist = SCREEN_DISTANCE_M
        self.screen_width = SCREEN_WIDTH_M
        self.screen_height_offset = 0.0
        self.screen_side_offset = 0.0
        self.screen_pitch = 0.0
        self.screen_yaw_offset = 0.0
        self.curve_angle_deg = self.default_curve_angle_deg
        self.holo_enabled = False
        self.convergence = DEFAULT_CONVERGENCE
        if has_valid_hmd:
            self.recenter(hmd_mat, True)
        else:
            self.screen_anchor = np.array([0.0, SCREEN_HEIGHT_OFFSET_M, 0.0], dtype=np.float32)
            self.screen_fwd_xz = np.array([0.0, 0.0, -1.0], dtype=np.float32)
            self.screen_yaw = 0.0
            self.neutral_hmd_pos = None

    def toggle_floor_mode(self):
        if abs(self.screen_pitch) <= np.pi * 0.25:
            self.screen_pitch = -np.pi * 0.5
            self.screen_height_offset = -1.0
        elif self.screen_pitch < -np.pi * 0.25:
            self.screen_pitch = np.pi * 0.5
            self.screen_height_offset = 1.25
        else:
            self.screen_pitch = 0.0
            self.screen_height_offset = 0.0

    def toggle_depth_slice_mode(self):
        order = ("masonry", "crop", "full")
        idx = order.index(self.depth_slice_mode) if self.depth_slice_mode in order else 0
        self.depth_slice_mode = order[(idx + 1) % len(order)]

    def cycle_depth_preset(self):
        self.depth_preset_idx = (self.depth_preset_idx + 1) % 3

    def _adjust_relief(self, delta_sign, step_scale=1.0):
        if self.backend_kind == "vr":
            self.depth_strength = float(np.clip(
                self.depth_strength + delta_sign * 0.02 * step_scale, 0.0, MAX_DEPTH_STRENGTH_VR
            ))
        else:
            self.depth_strength = float(np.clip(
                self.depth_strength + delta_sign * 0.05 * step_scale, 0.0, MAX_DEPTH_STRENGTH_ANAGLYPH
            ))

    def _adjust_convergence(self, delta_sign, step_scale=1.0):
        self.convergence = float(np.clip(
            self.convergence + delta_sign * 0.0015 * step_scale, -MAX_CONVERGENCE, MAX_CONVERGENCE
        ))

    def handle_keydown(self, key, hmd_mat, has_valid_hmd):
        if key == pygame.K_ESCAPE:
            return "quit"
        elif key == pygame.K_F1:
            self.recenter(hmd_mat, has_valid_hmd)
        elif key == pygame.K_F3:
            self.set_xbox_enabled(not self.enable_xbox)
        elif key == pygame.K_F4:
            return "toggle_dash_lock"
        elif key == pygame.K_F5:
            return "toggle_seat_lock"
        elif key == pygame.K_d:
            self.stereo_enabled = not self.stereo_enabled
        elif key == pygame.K_v:
            self.scroll_comp_enabled = not self.scroll_comp_enabled
        elif key == pygame.K_h:
            self.holo_enabled = not self.holo_enabled
        elif key == pygame.K_k:
            self.toggle_depth_slice_mode()
        elif key == pygame.K_j:
            self.cycle_depth_preset()
        elif key == pygame.K_9:
            self.curve_angle_deg = max(0.0, self.curve_angle_deg - 5.0)
        elif key == pygame.K_0:
            self.curve_angle_deg = min(140.0, self.curve_angle_deg + 5.0)
        elif key == pygame.K_g:
            self.palette_idx = (self.palette_idx + 1) % 2
        elif key == pygame.K_s:
            self.swap_lr = not self.swap_lr
        elif key == pygame.K_t:
            self.toggle_floor_mode()
        elif key == pygame.K_r:
            self.reset_pose(hmd_mat, has_valid_hmd)
        elif key == pygame.K_LEFTBRACKET:
            self._adjust_relief(-1.0, 1.0)
        elif key == pygame.K_RIGHTBRACKET:
            self._adjust_relief(1.0, 1.0)
        elif key == pygame.K_COMMA:
            self._adjust_convergence(-1.0, 1.0)
        elif key == pygame.K_PERIOD:
            self._adjust_convergence(1.0, 1.0)
        elif key == pygame.K_m:
            if self.backend_kind == "vr":
                self.mirror_mode_idx = (self.mirror_mode_idx + 1) % 3
            else:
                self.stereo_enabled = not self.stereo_enabled
        elif key == pygame.K_c:
            self.show_cursor = not self.show_cursor
        elif key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_UP):
            self.screen_width = min(8.0, self.screen_width + 0.2)
        elif key in (pygame.K_MINUS, pygame.K_DOWN):
            self.screen_width = max(1.0, self.screen_width - 0.2)
        elif key in (pygame.K_F11, pygame.K_f):
            return "toggle_fullscreen"
        elif key in (pygame.K_F2, pygame.K_o):
            return "toggle_clickthrough"
        elif key == pygame.K_p:
            self.enable_hmd_faux_parallax = not self.enable_hmd_faux_parallax
        elif key == pygame.K_l:
            self.enable_hmd_tracking = not self.enable_hmd_tracking
            return "toggle_hmd_lock"

        elif key == pygame.K_b:
            self.audio_sync_enabled = not self.audio_sync_enabled
            print(f"Audio Sync Aura/Zoom: {'ON' if self.audio_sync_enabled else 'OFF'}")
        return None

    def update_xbox(self, dt, hmd_mat, has_valid_hmd):
        if not self.enable_xbox:
            return

        self.pad.update()
        if not self.pad.connected:
            return

        if self.pad.pressed("A"):
            self.recenter(hmd_mat, has_valid_hmd)
        if self.pad.pressed("B"):
            self.holo_enabled = not self.holo_enabled
        if self.pad.pressed("START"):
            self.reset_pose(hmd_mat, has_valid_hmd)
        if self.pad.pressed("X"):
            self.toggle_floor_mode()
        if self.pad.pressed("Y"):
            self.stereo_enabled = not self.stereo_enabled
        if _safe_pressed(self.pad, "BACK"):
            self.toggle_depth_slice_mode()
        if _safe_pressed(self.pad, "L3"):
            self.cycle_depth_preset()

        if self.pad.ry != 0.0:
            self.screen_pitch = float(np.clip(self.screen_pitch + self.pad.ry * 1.4 * dt, -np.pi * 0.5, np.pi * 0.5))
        if self.pad.rx != 0.0:
            self.screen_yaw_offset = float(np.clip(self.screen_yaw_offset + self.pad.rx * 1.4 * dt, -np.pi * 0.5, np.pi * 0.5))

        # IF NEED BE TRY THIS VERSION/DIRECTION
        #    self.screen_yaw_offset = float(np.clip(self.screen_yaw_offset - self.pad.rx * 1.4 * dt, -np.pi * 0.5, np.pi * 0.5))

        if self.pad.ly != 0.0:
            self.screen_height_offset = float(np.clip(self.screen_height_offset + self.pad.ly * 1.2 * dt, -2.0, 2.0))
        if self.pad.lx != 0.0:
            self.screen_side_offset = float(np.clip(self.screen_side_offset + self.pad.lx * 1.2 * dt, -2.5, 2.5))

        if self.pad.lt != 0.0 or self.pad.rt != 0.0:
            self.screen_dist = float(np.clip(self.screen_dist + (self.pad.rt - self.pad.lt) * 1.5 * dt, 0.0, 8.0))
        if self.pad.held("LB"):
            self.screen_width = max(1.0, self.screen_width - 1.5 * dt)
        if self.pad.held("RB"):
            self.screen_width = min(8.0, self.screen_width + 1.5 * dt)

        if self.pad.held("DPAD_LEFT"):
            self._adjust_relief(-1.0, 8.0 * dt)
        if self.pad.held("DPAD_RIGHT"):
            self._adjust_relief(1.0, 8.0 * dt)
        if _safe_held(self.pad, "DPAD_DOWN"):
            self._adjust_convergence(-1.0, 8.0 * dt)
        if _safe_held(self.pad, "DPAD_UP"):
            self._adjust_convergence(1.0, 8.0 * dt)

    def compute_render_state(self, dt, hmd_mat, has_valid_hmd):
        screen_right_xz = np.array([np.cos(self.screen_yaw), 0.0, -np.sin(self.screen_yaw)], dtype=np.float32)
        center_xyz = (
            self.screen_anchor
            + self.screen_fwd_xz * self.screen_dist
            + screen_right_xz * self.screen_side_offset
            + np.array([0.0, self.screen_height_offset, 0.0], dtype=np.float32)
        )

        target_blend = 1.0 if self.holo_enabled else 0.0
        if self.holo_blend < target_blend:
            self.holo_blend = min(1.0, self.holo_blend + dt / 0.6)
        elif self.holo_blend > target_blend:
            self.holo_blend = max(0.0, self.holo_blend - dt / 0.6)

        if self.holo_blend > 0.0:
            self.holo_time += dt * self.holo_blend
            b = self.holo_blend * self.holo_blend * (3.0 - 2.0 * self.holo_blend)
            s_yaw = float(np.sin(HOLO_SPEED * self.holo_time))
            s_pitch = float(np.sin(HOLO_SPEED * 1.37 * self.holo_time))

            holo_yaw = b * float(np.radians(HOLO_YAW_DEG)) * s_yaw
            holo_pitch = b * float(np.radians(HOLO_PITCH_DEG)) * s_pitch
            holo_offset = (
                screen_right_xz * (b * HOLO_SWAY_M * s_yaw)
                + np.array([0.0, -b * HOLO_BOB_M * s_pitch, 0.0], dtype=np.float32)
            )
            holo_faux_x = -b * HOLO_PARALLAX * s_yaw
            holo_faux_y = b * HOLO_PARALLAX * s_pitch
        else:
            self.holo_time = 0.0
            holo_yaw = 0.0
            holo_pitch = 0.0
            holo_offset = np.zeros(3, dtype=np.float32)
            holo_faux_x = 0.0
            holo_faux_y = 0.0

        eff_center_xyz = center_xyz + holo_offset
        inv_screen_mat, inv_screen_bytes = make_screen_inv_matrix(
            eff_center_xyz,
            self.screen_yaw + self.screen_yaw_offset + holo_yaw,
            self.screen_pitch + holo_pitch,
        )

        if self.enable_hmd_faux_parallax:
            hmd_pos = hmd_mat[:3, 3]
            hmd_fwd = -hmd_mat[:3, 2]

            if has_valid_hmd and self.neutral_hmd_pos is None:
                self.neutral_hmd_pos = hmd_pos.copy()

            if self.neutral_hmd_pos is not None:
                to_scr = center_xyz - self.neutral_hmd_pos
                to_scr_len = float(np.linalg.norm(to_scr))
                ref_dir = (to_scr / to_scr_len) if to_scr_len > 1e-4 else -inv_screen_mat[2, :3]

                ref_up = np.cross(screen_right_xz, ref_dir)
                ref_up_len = float(np.linalg.norm(ref_up))
                ref_up = (ref_up / ref_up_len) if ref_up_len > 1e-4 else inv_screen_mat[1, :3]
                ref_right = np.cross(ref_dir, ref_up)

                head_delta = hmd_pos - self.neutral_hmd_pos
                dx = float(np.dot(head_delta, ref_right))
                dy = float(np.dot(head_delta, ref_up))
                dz = float(np.dot(head_delta, ref_dir))

                fwd_x = float(np.dot(hmd_fwd, ref_right))
                fwd_y = float(np.dot(hmd_fwd, ref_up))
            else:
                dx = dy = dz = 0.0
                fwd_x = fwd_y = 0.0

            lean_x = float(np.tanh(dx / 0.25)) * HEAD_LEAN_PARALLAX
            lean_y = float(np.tanh(dy / 0.25)) * HEAD_LEAN_PARALLAX
            turn_x = float(np.tanh(fwd_x / 0.30)) * HEAD_TURN_PARALLAX
            turn_y = float(np.tanh(fwd_y / 0.30)) * HEAD_TURN_PARALLAX

            z_norm = float(np.tanh(dz / 0.25))
            if z_norm >= 0.0:
                z_scale = 1.0 + z_norm * HEAD_Z_FORWARD_BOOST
                relief_mult = 1.0 + z_norm * HEAD_Z_RELIEF_BOOST
            else:
                z_scale = 1.0 + z_norm * HEAD_Z_BACK_REDUCE
                relief_mult = 1.0 + z_norm * (HEAD_Z_RELIEF_BOOST * 0.6)
        else:
            lean_x = lean_y = turn_x = turn_y = 0.0
            z_scale = 1.0
            relief_mult = 1.0

        # --- audio sync ---
        screen_scale = 1.0
        aura_intensity = 0.0
        aura_color = self.audio_aura_bass

        if self.audio_sync_enabled and self.audio_sync is not None:
            kick, snare, hihat = self.audio_sync.sample(dt)
            screen_scale = 1.0 + self.audio_zoom_strength * kick

            pulse = min(1.0, kick * 0.90 + snare * 0.55 + hihat * 0.40)
            aura_intensity = self.audio_aura_base + pulse * self.audio_aura_intensity

            w_snare = snare * 0.75
            w_hihat = hihat * 0.55
            w_sum = kick + w_snare + w_hihat
            if w_sum > 1e-4:
                aura_color = (
                    (self.audio_aura_bass[0] * kick + self.audio_aura_snare[0] * w_snare + self.audio_aura_hihat[0] * w_hihat) / w_sum,
                    (self.audio_aura_bass[1] * kick + self.audio_aura_snare[1] * w_snare + self.audio_aura_hihat[1] * w_hihat) / w_sum,
                    (self.audio_aura_bass[2] * kick + self.audio_aura_snare[2] * w_snare + self.audio_aura_hihat[2] * w_hihat) / w_sum,
                )
        elif self.audio_sync is not None:
            self.audio_sync.reset_smooth()
        # ------------------

        return {
            "inv_screen_bytes": inv_screen_bytes,
            "faux_parallax": (lean_x + turn_x + holo_faux_x, lean_y + turn_y + holo_faux_y),
            "z_scale": z_scale,
            "depth_eff": self.depth_strength * relief_mult,
            "screen_scale": screen_scale,
            "aura_color": aura_color,
            "aura_intensity": aura_intensity,
        }