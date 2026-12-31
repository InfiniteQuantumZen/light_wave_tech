import numpy as np
import moderngl

MIRROR_MODES = ["2D", "Anaglyph", "Off"]
PALETTE_NAMES = ["RC", "GM"]


def _set_uniform(prog, name, value):
    if name in prog:
        prog[name].value = value


def _write_uniform(prog, name, raw_bytes):
    if name in prog:
        prog[name].write(raw_bytes)


_FULLSCREEN_VERT = """
#version 330
in vec2 in_vert;
out vec2 v_uv;
void main() {
    v_uv = in_vert * 0.5 + 0.5;
    gl_Position = vec4(in_vert, 0.0, 1.0);
}
"""

_DEPTH_MAP_GLSL = """
uniform float u_scroll_dy_uv;
uniform vec4 u_feed_bounds; // (x0, y0, x1, y1) in [0..1]

float sample_depth_map(sampler2D tex_depth, vec2 uv, float depth_strength) {
    float bezel = smoothstep(0.0, 0.015, uv.x)
                * smoothstep(0.0, 0.015, 1.0 - uv.x)
                * smoothstep(0.0, 0.015, uv.y)
                * smoothstep(0.0, 0.015, 1.0 - uv.y);

    vec2 d_uv = uv;
    if (abs(u_scroll_dy_uv) > 1e-5 &&
        uv.x >= u_feed_bounds.x && uv.x <= u_feed_bounds.z &&
        uv.y >= u_feed_bounds.y && uv.y <= u_feed_bounds.w) {
        float shifted_y = uv.y + u_scroll_dy_uv;
        if (shifted_y < u_feed_bounds.y || shifted_y > u_feed_bounds.w) {
            return 0.0;
        }
        d_uv.y = shifted_y;
    }

    float d = texture(tex_depth, d_uv).r - 0.5;
    return d * bezel * depth_strength;
}

vec3 raymarch_depth_color(
    sampler2D tex_screen,
    sampler2D tex_depth,
    vec2 uv,
    vec2 ray_slope,
    float depth_strength
) {
    if (depth_strength <= 0.001) {
        return texture(tex_screen, uv).rgb;
    }

    const int STEPS = 24;
    float z_top =  0.5 * depth_strength;
    float z_bot = -0.5 * depth_strength;
    float dz = (z_top - z_bot) / float(STEPS);
    float prev_diff = -1.0;
    float prev_surf = z_top;

    for (int i = 0; i <= STEPS; i++) {
        float z = z_top - float(i) * dz;
        vec2 test_uv = clamp(uv + ray_slope * z, 0.0005, 0.9995);
        float surface_z = sample_depth_map(tex_depth, test_uv, depth_strength);
        float diff = z - surface_z;

        if (diff <= 0.0) {
            if (i == 0 || prev_diff <= 0.0) {
                return texture(tex_screen, test_uv).rgb;
            }
            float z_prev = z + dz;
            float w = prev_diff / (prev_diff - diff);
            float hit_z = z_prev - w * dz;
            vec2 hit_uv = clamp(uv + ray_slope * hit_z, 0.0005, 0.9995);
            vec3 hit_col = texture(tex_screen, hit_uv).rgb;

            float jump = surface_z - prev_surf;
            float cliff_thresh = 0.08 * depth_strength;
            if (jump > cliff_thresh && (surface_z - z_prev) > 0.75 * dz) {
                vec2 prev_uv = clamp(uv + ray_slope * z_prev, 0.0005, 0.9995);
                vec2 bg_uv = clamp(prev_uv + (prev_uv - test_uv) * 0.5, 0.0005, 0.9995);
                float bg_w = smoothstep(cliff_thresh, 0.24 * depth_strength, jump) * 0.85;
                vec3 bg_col = texture(tex_screen, bg_uv).rgb;
                return mix(hit_col, bg_col, bg_w);
            }
            return hit_col;
        }
        prev_diff = diff;
        prev_surf = surface_z;
    }
    return texture(tex_screen, uv).rgb;
}
"""

_DUBOIS_GLSL = """
vec3 to_linear(vec3 c) { return pow(max(c, vec3(0.0)), vec3(2.2)); }
vec3 to_srgb(vec3 c)   { return pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2)); }

vec3 dubois_anaglyph(vec3 L_srgb, vec3 R_srgb, int palette) {
    vec3 L = to_linear(L_srgb);
    vec3 R = to_linear(R_srgb);
    vec3 out_L, out_R;

    if (palette == 1) {
        out_L = vec3(
            dot(vec3(-0.062, -0.158, -0.039), L),
            dot(vec3( 0.284,  0.668,  0.143), L),
            dot(vec3(-0.015, -0.027,  0.021), L)
        );
        out_R = vec3(
            dot(vec3( 0.529,  0.705,  0.024), R),
            dot(vec3(-0.016, -0.015, -0.065), R),
            dot(vec3( 0.009,  0.075,  0.937), R)
        );
    } else {
        out_L = vec3(
            dot(vec3( 0.437,  0.449,  0.164), L),
            dot(vec3(-0.062, -0.062, -0.024), L),
            dot(vec3(-0.048, -0.050, -0.017), L)
        );
        out_R = vec3(
            dot(vec3(-0.011, -0.032, -0.007), R),
            dot(vec3( 0.377,  0.761,  0.009), R),
            dot(vec3(-0.026, -0.093,  1.234), R)
        );
    }
    return to_srgb(out_L + out_R);
}
"""

_CURSOR_GLSL = """
vec3 draw_cursor(vec3 color, vec2 cursor_plane_uv, vec2 cursor_uv, vec2 screen_res) {
    vec2 d = (cursor_plane_uv - cursor_uv) * screen_res;
    if (d.x >= -2.0 && d.x <= 16.0 && d.y >= -2.0 && d.y <= 21.0) {
        bool in_fill = (d.x >= 0.0 && d.y >= d.x && d.y <= (18.0 - 0.3846 * d.x));
        bool in_edge = (d.x >= -1.5 && d.x <= 14.5 && d.y >= (d.x - 2.0) && d.y <= (19.5 - 0.3846 * d.x));
        if (in_fill) return vec3(1.0);
        if (in_edge) return vec3(0.0);
    }
    return color;
}
"""

_SCREEN_INTERSECT_GLSL = """
uniform float u_curve_rad; // 0.0 = flat plane

bool intersect_virtual_screen(
    vec3 scr_ro,
    vec3 scr_rd,
    vec2 half_size,
    out vec2 out_uv,
    out vec2 out_uv_slope
) {
    if (u_curve_rad < 0.004) {
        if (scr_rd.z >= -1e-5) return false;
        float t = -scr_ro.z / scr_rd.z;
        if (t <= 0.0) return false;
        vec3 hit = scr_ro + scr_rd * t;
        if (abs(hit.x) > half_size.x || abs(hit.y) > half_size.y) return false;
        out_uv = vec2(
            (hit.x / half_size.x) * 0.5 + 0.5,
            0.5 - (hit.y / half_size.y) * 0.5
        );
        out_uv_slope = vec2(
            (scr_rd.x / scr_rd.z) / (2.0 * half_size.x),
           -(scr_rd.y / scr_rd.z) / (2.0 * half_size.y)
        );
        return true;
    }

    float R = (2.0 * half_size.x) / u_curve_rad;
    float oz = scr_ro.z - R;
    float a = scr_rd.x * scr_rd.x + scr_rd.z * scr_rd.z;
    if (a < 1e-8) return false;
    float b = scr_ro.x * scr_rd.x + oz * scr_rd.z;
    float c = scr_ro.x * scr_ro.x + oz * oz - R * R;
    float disc = b * b - a * c;
    if (disc < 0.0) return false;

    float s = sqrt(disc);
    float t = (b <= 0.0) ? ((-b + s) / a) : (-c / (b + s));
    if (t <= 0.0) return false;

    vec3 hit = scr_ro + scr_rd * t;
    if (abs(hit.y) > half_size.y) return false;

    float phi = atan(hit.x, R - hit.z);
    if (abs(phi) > 0.5 * u_curve_rad) return false;

    float cp = cos(phi);
    float sp = sin(phi);
    float d_n = -scr_rd.x * sp + scr_rd.z * cp;
    if (d_n >= -1e-5) return false;

    float d_t = scr_rd.x * cp + scr_rd.z * sp;
    float d_u = scr_rd.y;

    out_uv = vec2((phi / u_curve_rad) + 0.5, 0.5 - (hit.y / half_size.y) * 0.5);
    out_uv_slope = vec2(
        (d_t / d_n) / (2.0 * half_size.x),
       -(d_u / d_n) / (2.0 * half_size.y)
    );
    return true;
}
"""

_SCREEN_AURA_GLSL = """
uniform vec3 u_aura_color;
uniform float u_aura_intensity;
uniform float u_aura_width;
uniform float u_aura_falloff;
uniform float u_aura_ambilight;

vec3 eval_screen_aura(
    vec3 bg,
    sampler2D tex_screen,
    vec3 scr_ro,
    vec3 scr_rd,
    vec2 half_size
) {
    if (u_aura_intensity <= 0.001 || u_aura_width <= 0.001) {
        return bg;
    }

    float edge_dist = 0.0;
    vec2 raw_uv = vec2(0.5);

    if (u_curve_rad < 0.004) {
        if (scr_rd.z >= -1e-5) return bg;
        float t = -scr_ro.z / scr_rd.z;
        if (t <= 0.0) return bg;
        vec3 hit = scr_ro + scr_rd * t;
        float dx = max(0.0, abs(hit.x) - half_size.x);
        float dy = max(0.0, abs(hit.y) - half_size.y);
        edge_dist = length(vec2(dx, dy));
        raw_uv = vec2(
            (hit.x / half_size.x) * 0.5 + 0.5,
            0.5 - (hit.y / half_size.y) * 0.5
        );
    } else {
        float R = (2.0 * half_size.x) / u_curve_rad;
        float oz = scr_ro.z - R;
        float a = scr_rd.x * scr_rd.x + scr_rd.z * scr_rd.z;
        if (a < 1e-8) return bg;
        float b = scr_ro.x * scr_rd.x + oz * scr_rd.z;
        float c = scr_ro.x * scr_ro.x + oz * oz - R * R;
        float disc = b * b - a * c;
        if (disc < 0.0) return bg;

        float s = sqrt(disc);
        float t = (b <= 0.0) ? ((-b + s) / a) : (-c / (b + s));
        if (t <= 0.0) return bg;

        vec3 hit = scr_ro + scr_rd * t;
        float phi = atan(hit.x, R - hit.z);
        float cp = cos(phi);
        float sp = sin(phi);
        float d_n = -scr_rd.x * sp + scr_rd.z * cp;
        if (d_n >= -1e-5) return bg;

        float dx = max(0.0, (abs(phi) - 0.5 * u_curve_rad) * R);
        float dy = max(0.0, abs(hit.y) - half_size.y);
        edge_dist = length(vec2(dx, dy));
        raw_uv = vec2(
            (phi / u_curve_rad) + 0.5,
            0.5 - (hit.y / half_size.y) * 0.5
        );
    }

    if (edge_dist >= u_aura_width) return bg;

    float norm_d = clamp(edge_dist / max(u_aura_width, 0.001), 0.0, 1.0);
    float glow = pow(max(1.0 - norm_d, 1e-4), max(u_aura_falloff, 0.2))
               * (1.0 - smoothstep(0.85, 1.0, norm_d));

    vec3 edge_col = textureLod(tex_screen, clamp(raw_uv, 0.004, 0.996), 5.0).rgb;
    vec3 aura_rgb = mix(u_aura_color, edge_col * 1.35 + u_aura_color * 0.45, u_aura_ambilight);
    return clamp(bg + aura_rgb * (u_aura_intensity * glow), 0.0, 1.0);
}
"""


# ==========================================
# 1-PASS JOINT BILATERAL UPSAMPLER (RGB-GUIDED + SCROLL-ALIGNED)
# ==========================================
class JointBilateralUpsampleShader:
    def __init__(self, ctx):
        self.ctx = ctx
        self.prog = ctx.program(
            vertex_shader=_FULLSCREEN_VERT,
            fragment_shader="""
            #version 330
            in vec2 v_uv;
            uniform sampler2D tex_screen;
            uniform sampler2D tex_depth;
            uniform vec2 u_depth_res;
            uniform float u_scroll_dy_uv;
            uniform vec4 u_feed_bounds;
            out vec4 f_color;

            vec2 aligned_rgb_uv(vec2 depth_uv) {
                if (abs(u_scroll_dy_uv) > 1e-5 &&
                    depth_uv.x >= u_feed_bounds.x && depth_uv.x <= u_feed_bounds.z &&
                    depth_uv.y >= u_feed_bounds.y && depth_uv.y <= u_feed_bounds.w) {
                    float ry = clamp(depth_uv.y - u_scroll_dy_uv, u_feed_bounds.y, u_feed_bounds.w);
                    return vec2(depth_uv.x, ry);
                }
                return depth_uv;
            }

            void main() {
                vec3 rgb0 = texture(tex_screen, aligned_rgb_uv(v_uv)).rgb;
                float d0 = texture(tex_depth, v_uv).r;
                vec2 step_uv = 1.25 / max(u_depth_res, vec2(64.0));

                float sum_w = 0.0;
                float sum_d = 0.0;
                const float INV_2_SIGMA_S2 = 0.5;
                const float INV_2_SIGMA_R2 = 1.0 / 0.0128;

                for (int dy = -1; dy <= 1; dy++) {
                    for (int dx = -1; dx <= 1; dx++) {
                        vec2 offset = vec2(float(dx), float(dy));
                        vec2 suv = clamp(v_uv + offset * step_uv, 0.0005, 0.9995);
                        vec3 rgb_s = texture(tex_screen, aligned_rgb_uv(suv)).rgb;
                        float d_s = texture(tex_depth, suv).r;

                        vec3 dc = rgb_s - rgb0;
                        float r2 = dot(dc, dc);
                        float s2 = dot(offset, offset);

                        float w = exp(-(s2 * INV_2_SIGMA_S2 + r2 * INV_2_SIGMA_R2));
                        sum_w += w;
                        sum_d += w * d_s;
                    }
                }

                float refined = (sum_w > 1e-5) ? (sum_d / sum_w) : d0;
                f_color = vec4(refined, 0.0, 0.0, 1.0);
            }
            """,
        )
        vbo = ctx.buffer(np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype="f4").tobytes())
        self.vao = ctx.vertex_array(self.prog, [(vbo, "2f", "in_vert")])

    def render(self, tex_screen, tex_depth, depth_res, scroll_dy_uv=0.0, feed_bounds=(0.0, 0.0, 0.0, 0.0)):
        tex_screen.use(location=0)
        tex_depth.use(location=1)
        _set_uniform(self.prog, "tex_screen", 0)
        _set_uniform(self.prog, "tex_depth", 1)
        _set_uniform(self.prog, "u_depth_res", (float(depth_res[0]), float(depth_res[1])))
        _set_uniform(self.prog, "u_scroll_dy_uv", float(scroll_dy_uv))
        _set_uniform(self.prog, "u_feed_bounds", tuple(float(v) for v in feed_bounds))
        self.vao.render(moderngl.TRIANGLE_STRIP)


# ==========================================
# PIVOT A: DEPTHAI VR THEATER SHADER
# ==========================================
class DepthVRShader:
    def __init__(self, ctx):
        self.ctx = ctx
        self.prog = ctx.program(
            vertex_shader=_FULLSCREEN_VERT,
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

            uniform int u_eye_index;
            uniform float u_stereo_enabled;
            uniform float u_convergence;
            uniform float u_depth_strength;
            uniform float u_swap_lr;

            uniform vec2 u_faux_parallax;
            uniform float u_z_scale;

            uniform sampler2D tex_screen;
            uniform sampler2D tex_depth;
            out vec4 f_color;
            """ + _DEPTH_MAP_GLSL + _CURSOR_GLSL + _SCREEN_INTERSECT_GLSL + _SCREEN_AURA_GLSL + """

            void main() {
                vec2 ndc = (gl_FragCoord.xy / u_resolution) * 2.0 - 1.0;
                vec4 target = u_inv_proj * vec4(ndc, -1.0, 1.0);
                vec3 local_rd = normalize(target.xyz / target.w);

                vec3 world_ro = (u_hmd_pose * vec4(u_eye_pos, 1.0)).xyz;
                vec3 world_rd = normalize((u_hmd_pose * vec4(local_rd, 0.0)).xyz);

                vec3 scr_ro = (u_inv_screen_pose * vec4(world_ro, 1.0)).xyz;
                vec3 scr_rd = normalize((u_inv_screen_pose * vec4(world_rd, 0.0)).xyz);

                vec3 color = vec3(0.02, 0.02, 0.025);

                vec2 uv, uv_slope;
                if (intersect_virtual_screen(scr_ro, scr_rd, u_screen_half_size, uv, uv_slope)) {
                    vec2 faux_slope = vec2(
                         u_faux_parallax.x / (2.0 * u_screen_half_size.x),
                        -u_faux_parallax.y / (2.0 * u_screen_half_size.y)
                    );
                    vec2 ray_slope = uv_slope * u_z_scale + faux_slope;

                    bool stereo_on = (u_stereo_enabled > 0.5);
                    bool swap = (u_swap_lr > 0.5);
                    int eff_eye = stereo_on ? (swap ? (1 - u_eye_index) : u_eye_index) : 0;
                    float eye_sign = stereo_on ? ((eff_eye == 0) ? -1.0 : 1.0) : 0.0;

                    vec2 base_uv = clamp(uv + vec2(eye_sign * u_convergence, 0.0), 0.0005, 0.9995);
                    float relief = stereo_on ? u_depth_strength : 0.0;

                    color = raymarch_depth_color(tex_screen, tex_depth, base_uv, ray_slope, relief);

                    if (u_cursor_visible > 0.5) {
                        float cursor_z = stereo_on
                            ? sample_depth_map(tex_depth, clamp(u_cursor_uv, 0.001, 0.999), u_depth_strength)
                            : 0.0;
                        vec2 cursor_plane_uv = base_uv + ray_slope * cursor_z;
                        color = draw_cursor(color, cursor_plane_uv, u_cursor_uv, u_screen_res);
                    }
                } else {
                    color = eval_screen_aura(color, tex_screen, scr_ro, scr_rd, u_screen_half_size);
                }

                f_color = vec4(color, 1.0);
            }
            """,
        )
        vbo = ctx.buffer(np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype="f4").tobytes())
        self.vao = ctx.vertex_array(self.prog, [(vbo, "2f", "in_vert")])

    def render(
        self, eye_index, resolution, inv_proj_bytes, eye_pos,
        hmd_pose_bytes, state, tex_screen, tex_depth_refined,
        screen_res, cursor_uv, cursor_vis, rig,
        scroll_dy_uv=0.0, feed_bounds=(0.0, 0.0, 0.0, 0.0)
    ):
        tex_screen.use(location=0)
        tex_depth_refined.use(location=1)
        _set_uniform(self.prog, "tex_screen", 0)
        _set_uniform(self.prog, "tex_depth", 1)

        _set_uniform(self.prog, "u_resolution", resolution)
        _write_uniform(self.prog, "u_inv_proj", inv_proj_bytes)
        _set_uniform(self.prog, "u_eye_pos", eye_pos)
        _write_uniform(self.prog, "u_hmd_pose", hmd_pose_bytes)
        _write_uniform(self.prog, "u_inv_screen_pose", state["inv_screen_bytes"])

        tex_w, tex_h = screen_res
        aspect = tex_w / float(tex_h)
        scale = float(state.get("screen_scale", 1.0))
        half_w = rig.screen_width * scale * 0.5
        half_h = (rig.screen_width * scale / aspect) * 0.5
        _set_uniform(self.prog, "u_screen_half_size", (half_w, half_h))
        _set_uniform(self.prog, "u_screen_res", (float(tex_w), float(tex_h)))
        _set_uniform(self.prog, "u_cursor_uv", cursor_uv)
        _set_uniform(self.prog, "u_cursor_visible", cursor_vis)

        _set_uniform(self.prog, "u_eye_index", int(eye_index))
        _set_uniform(self.prog, "u_stereo_enabled", 1.0 if rig.stereo_enabled else 0.0)
        _set_uniform(self.prog, "u_convergence", float(rig.convergence))
        _set_uniform(self.prog, "u_depth_strength", float(state["depth_eff"]))
        _set_uniform(self.prog, "u_swap_lr", 1.0 if rig.swap_lr else 0.0)
        _set_uniform(self.prog, "u_faux_parallax", state["faux_parallax"])
        _set_uniform(self.prog, "u_z_scale", float(state["z_scale"]))
        _set_uniform(self.prog, "u_scroll_dy_uv", float(scroll_dy_uv))
        _set_uniform(self.prog, "u_feed_bounds", tuple(float(v) for v in feed_bounds))
        _set_uniform(self.prog, "u_curve_rad", float(np.radians(getattr(rig, "curve_angle_deg", 0.0))))

        # --- audio sync ---
        _set_uniform(self.prog, "u_aura_color", tuple(float(v) for v in state.get("aura_color", (0.15, 0.55, 1.0))))
        _set_uniform(self.prog, "u_aura_intensity", float(state.get("aura_intensity", 0.0)))
        _set_uniform(self.prog, "u_aura_width", float(getattr(rig, "audio_aura_width_m", 0.38)))
        _set_uniform(self.prog, "u_aura_falloff", float(getattr(rig, "audio_aura_falloff", 2.2)))
        _set_uniform(self.prog, "u_aura_ambilight", float(getattr(rig, "audio_aura_ambilight", 0.45)))

        self.vao.render(moderngl.TRIANGLE_STRIP)


# ==========================================
# DUBOIS COMPOSITE SHADER (FOR VR ANAGLYPH MIRROR)
# ==========================================
class DuboisCompositeShader:
    def __init__(self, ctx):
        self.ctx = ctx
        self.prog = ctx.program(
            vertex_shader=_FULLSCREEN_VERT,
            fragment_shader="""
            #version 330
            in vec2 v_uv;
            uniform sampler2D tex_left;
            uniform sampler2D tex_right;
            uniform int u_palette;
            out vec4 f_color;
            """ + _DUBOIS_GLSL + """
            void main() {
                vec3 L = texture(tex_left, v_uv).rgb;
                vec3 R = texture(tex_right, v_uv).rgb;
                f_color = vec4(dubois_anaglyph(L, R, u_palette), 1.0);
            }
            """,
        )
        vbo = ctx.buffer(np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype="f4").tobytes())
        self.vao = ctx.vertex_array(self.prog, [(vbo, "2f", "in_vert")])

    def render(self, left_tex, right_tex, palette_idx=0):
        left_tex.use(location=0)
        right_tex.use(location=1)
        _set_uniform(self.prog, "tex_left", 0)
        _set_uniform(self.prog, "tex_right", 1)
        _set_uniform(self.prog, "u_palette", int(palette_idx))
        self.vao.render(moderngl.TRIANGLE_STRIP)


# ==========================================
# PIVOT B: SINGLE-PASS DEPTHAI ANAGLYPH SHADER
# ==========================================
class DepthAnaglyphShader:
    def __init__(self, ctx):
        self.ctx = ctx
        self.prog = ctx.program(
            vertex_shader=_FULLSCREEN_VERT,
            fragment_shader="""
            #version 330
            uniform vec2 u_resolution;
            uniform mat4 u_inv_proj;
            uniform mat4 u_hmd_pose;

            uniform mat4 u_inv_screen_pose;
            uniform vec2 u_screen_half_size;
            uniform vec2 u_screen_res;
            uniform vec2 u_cursor_uv;
            uniform float u_cursor_visible;

            uniform float u_stereo_enabled;
            uniform int u_palette;
            uniform float u_ipd;
            uniform float u_depth_strength;
            uniform float u_convergence;
            uniform float u_swap_lr;

            uniform sampler2D tex_screen;
            uniform sampler2D tex_depth;
            out vec4 f_color;
            """ + _DEPTH_MAP_GLSL + _DUBOIS_GLSL + _CURSOR_GLSL + _SCREEN_INTERSECT_GLSL + _SCREEN_AURA_GLSL + """

            vec3 trace_eye(int eye_idx, vec3 eye_pos, vec3 local_rd, bool apply_stereo) {
                vec3 world_ro = (u_hmd_pose * vec4(eye_pos, 1.0)).xyz;
                vec3 world_rd = normalize((u_hmd_pose * vec4(local_rd, 0.0)).xyz);

                vec3 scr_ro = (u_inv_screen_pose * vec4(world_ro, 1.0)).xyz;
                vec3 scr_rd = normalize((u_inv_screen_pose * vec4(world_rd, 0.0)).xyz);

                vec3 color = vec3(0.02, 0.02, 0.025);
                vec2 uv, uv_slope;
                if (intersect_virtual_screen(scr_ro, scr_rd, u_screen_half_size, uv, uv_slope)) {
                    float eye_sign = apply_stereo ? ((eye_idx == 0) ? -1.0 : 1.0) : 0.0;
                    vec2 conv_uv = clamp(uv + vec2(eye_sign * u_convergence, 0.0), 0.0005, 0.9995);

                    if (apply_stereo) {
                        color = raymarch_depth_color(tex_screen, tex_depth, conv_uv, uv_slope, u_depth_strength);
                    } else {
                        color = texture(tex_screen, conv_uv).rgb;
                    }

                    if (u_cursor_visible > 0.5) {
                        float cursor_z = apply_stereo
                            ? (0.04 + sample_depth_map(tex_depth, clamp(u_cursor_uv, 0.001, 0.999), u_depth_strength))
                            : 0.0;
                        vec2 cursor_plane_uv = conv_uv + uv_slope * cursor_z;
                        color = draw_cursor(color, cursor_plane_uv, u_cursor_uv, u_screen_res);
                    }
                } else {
                    color = eval_screen_aura(color, tex_screen, scr_ro, scr_rd, u_screen_half_size);
                }

                return color;
            }

            void main() {
                vec2 ndc = (gl_FragCoord.xy / u_resolution) * 2.0 - 1.0;
                vec4 target = u_inv_proj * vec4(ndc, -1.0, 1.0);
                vec3 local_rd = normalize(target.xyz / target.w);

                if (u_stereo_enabled < 0.5) {
                    vec3 c = trace_eye(0, vec3(0.0), local_rd, false);
                    f_color = vec4(c, 1.0);
                } else {
                    float half_ipd = 0.5 * u_ipd;
                    vec3 col_L = trace_eye(0, vec3(-half_ipd, 0.0, 0.0), local_rd, true);
                    vec3 col_R = trace_eye(1, vec3( half_ipd, 0.0, 0.0), local_rd, true);
                    if (u_swap_lr > 0.5) {
                        vec3 tmp = col_L; col_L = col_R; col_R = tmp;
                    }
                    f_color = vec4(dubois_anaglyph(col_L, col_R, u_palette), 1.0);
                }
            }
            """,
        )
        vbo = ctx.buffer(np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype="f4").tobytes())
        self.vao = ctx.vertex_array(self.prog, [(vbo, "2f", "in_vert")])

    def render(
        self, resolution, inv_proj_bytes, hmd_pose_bytes, state,
        tex_screen, tex_depth_refined, screen_res, cursor_uv, cursor_vis, rig,
        scroll_dy_uv=0.0, feed_bounds=(0.0, 0.0, 0.0, 0.0)
    ):
        tex_screen.use(location=0)
        tex_depth_refined.use(location=1)
        _set_uniform(self.prog, "tex_screen", 0)
        _set_uniform(self.prog, "tex_depth", 1)

        _set_uniform(self.prog, "u_resolution", resolution)
        _write_uniform(self.prog, "u_inv_proj", inv_proj_bytes)
        _write_uniform(self.prog, "u_hmd_pose", hmd_pose_bytes)
        _write_uniform(self.prog, "u_inv_screen_pose", state["inv_screen_bytes"])

        tex_w, tex_h = screen_res
        aspect = tex_w / float(tex_h)
        scale = float(state.get("screen_scale", 1.0))
        half_w = rig.screen_width * scale * 0.5
        half_h = (rig.screen_width * scale / aspect) * 0.5
        _set_uniform(self.prog, "u_screen_half_size", (half_w, half_h))
        _set_uniform(self.prog, "u_screen_res", (float(tex_w), float(tex_h)))
        _set_uniform(self.prog, "u_cursor_uv", cursor_uv)
        _set_uniform(self.prog, "u_cursor_visible", cursor_vis)

        _set_uniform(self.prog, "u_stereo_enabled", 1.0 if rig.stereo_enabled else 0.0)
        _set_uniform(self.prog, "u_palette", int(rig.palette_idx))
        _set_uniform(self.prog, "u_ipd", float(rig.virtual_ipd))
        _set_uniform(self.prog, "u_depth_strength", float(state["depth_eff"]))
        _set_uniform(self.prog, "u_convergence", float(rig.convergence))
        _set_uniform(self.prog, "u_swap_lr", 1.0 if rig.swap_lr else 0.0)
        _set_uniform(self.prog, "u_scroll_dy_uv", float(scroll_dy_uv))
        _set_uniform(self.prog, "u_feed_bounds", tuple(float(v) for v in feed_bounds))
        _set_uniform(self.prog, "u_curve_rad", float(np.radians(getattr(rig, "curve_angle_deg", 0.0))))

        # --- audio sync ---
        _set_uniform(self.prog, "u_aura_color", tuple(float(v) for v in state.get("aura_color", (0.15, 0.55, 1.0))))
        _set_uniform(self.prog, "u_aura_intensity", float(state.get("aura_intensity", 0.0)))
        _set_uniform(self.prog, "u_aura_width", float(getattr(rig, "audio_aura_width_m", 0.38)))
        _set_uniform(self.prog, "u_aura_falloff", float(getattr(rig, "audio_aura_falloff", 2.2)))
        _set_uniform(self.prog, "u_aura_ambilight", float(getattr(rig, "audio_aura_ambilight", 0.45)))

        self.vao.render(moderngl.TRIANGLE_STRIP)