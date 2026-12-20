import os
import threading
import time
import traceback
import numpy as np
import torch
import torch.nn.functional as F

from trt_depth import (
    DEFAULT_TRT_CACHE_DIR,
    DEPTH_QUALITY_PRESETS,
    FALLBACK_DEPTH_MODEL_ID,
    HAS_TENSORRT,
    TrtDepthEngineManager,
    compute_full_bucket_hw,
    load_image_norm_stats,
)

DEFAULT_DEPTH_MODEL_PATH = r"S:\light_wave_tech\TOOLS\VR\models\depth_anything\v2\small"
MAX_MASONRY_SLICES = 32
CANVAS_MAX_SIDE = 1280


def _find_runs(mask_1d, min_len=1):
    padded = np.empty(len(mask_1d) + 2, dtype=bool)
    padded[0] = False
    padded[1:-1] = mask_1d
    padded[-1] = False
    diff = np.diff(padded.astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    return [(int(s), int(e)) for s, e in zip(starts, ends) if (e - s) >= min_len]


def _finalize_outer_crop(
    H, W, Hs, Ws, det_stride,
    left_match_np, right_match_np, left_max, right_max,
    row_scan_fn,
):
    x0 = 0
    if left_max <= 42:
        while x0 < Ws and left_match_np[x0]:
            x0 += 1

    x1 = Ws
    if right_max <= 42:
        while x1 > x0 and right_match_np[x1 - 1]:
            x1 -= 1

    min_bar_x = max(8, int(0.025 * Ws))
    if x0 < min_bar_x:
        x0 = 0
    if (Ws - x1) < min_bar_x:
        x1 = Ws

    if (x1 - x0) < int(0.15 * Ws):
        return (0, 0, W, H, True)

    col_margin = min(4, max(0, (x1 - x0) // 16))
    ix0 = x0 + col_margin
    ix1 = x1 - col_margin
    if ix1 <= ix0:
        return (0, 0, W, H, True)

    top_match_np, bot_match_np, top_max, bot_max = row_scan_fn(ix0, ix1)

    y0 = 0
    if top_max <= 42:
        while y0 < Hs and top_match_np[y0]:
            y0 += 1

    y1 = Hs
    if bot_max <= 42:
        while y1 > y0 and bot_match_np[y1 - 1]:
            y1 -= 1

    min_bar_y = max(8, int(0.025 * Hs))
    if y0 < min_bar_y:
        y0 = 0
    if (Hs - y1) < min_bar_y:
        y1 = Hs

    if (y1 - y0) < int(0.15 * Hs):
        return (0, 0, W, H, True)

    fx0 = max(0, x0 * det_stride)
    fy0 = max(0, y0 * det_stride)
    fx1 = min(W, x1 * det_stride)
    fy1 = min(H, y1 * det_stride)
    return (fx0, fy0, fx1, fy1, False)


def detect_outer_video_crop(bgr):
    """
    Scan inward from the 4 outer screen edges for uniform black or dark-gray
    pillarbox/letterbox bars, ignoring dark content inside the video frame.
    """
    H, W = bgr.shape[:2]
    if H < 64 or W < 64:
        return (0, 0, W, H, False)
    det_stride = 2 if min(H, W) >= 480 else 1
    small = bgr[::det_stride, ::det_stride].astype(np.int16)
    Hs, Ws = small.shape[:2]

    left_ref = np.median(small[:, :2].reshape(-1, 3), axis=0).astype(np.int16)
    right_ref = np.median(small[:, -2:].reshape(-1, 3), axis=0).astype(np.int16)

    left_match = (np.abs(small - left_ref).max(axis=2) <= 6).mean(axis=0) >= 0.96
    right_match = (np.abs(small - right_ref).max(axis=2) <= 6).mean(axis=0) >= 0.96

    def _row_scan(ix0, ix1):
        sub = small[:, ix0:ix1]
        top_ref = np.median(sub[:2].reshape(-1, 3), axis=0).astype(np.int16)
        bot_ref = np.median(sub[-2:].reshape(-1, 3), axis=0).astype(np.int16)
        top_m = (np.abs(sub - top_ref).max(axis=2) <= 6).mean(axis=1) >= 0.96
        bot_m = (np.abs(sub - bot_ref).max(axis=2) <= 6).mean(axis=1) >= 0.96
        return top_m, bot_m, int(top_ref.max()), int(bot_ref.max())

    return _finalize_outer_crop(
        H, W, Hs, Ws, det_stride,
        left_match, right_match, int(left_ref.max()), int(right_ref.max()),
        _row_scan,
    )


def detect_outer_video_crop_gpu(t_bgr):
    """GPU-resident edge-inward pillarbox/letterbox crop detector."""
    H, W = int(t_bgr.shape[0]), int(t_bgr.shape[1])
    if H < 64 or W < 64:
        return (0, 0, W, H, False)
    det_stride = 2 if min(H, W) >= 480 else 1
    small = t_bgr[::det_stride, ::det_stride].to(torch.int16)
    Hs, Ws = int(small.shape[0]), int(small.shape[1])

    left_ref = torch.median(small[:, :2].reshape(-1, 3).float(), dim=0).values.to(torch.int16)
    right_ref = torch.median(small[:, -2:].reshape(-1, 3).float(), dim=0).values.to(torch.int16)

    left_match = ((small - left_ref).abs().max(dim=2).values <= 6).float().mean(dim=0) >= 0.96
    right_match = ((small - right_ref).abs().max(dim=2).values <= 6).float().mean(dim=0) >= 0.96
    lr_np = torch.stack([left_match, right_match], dim=0).cpu().numpy()
    lr_max = torch.stack([left_ref.max(), right_ref.max()]).cpu().tolist()

    def _row_scan(ix0, ix1):
        sub = small[:, ix0:ix1]
        top_ref = torch.median(sub[:2].reshape(-1, 3).float(), dim=0).values.to(torch.int16)
        bot_ref = torch.median(sub[-2:].reshape(-1, 3).float(), dim=0).values.to(torch.int16)
        top_m = ((sub - top_ref).abs().max(dim=2).values <= 6).float().mean(dim=1) >= 0.96
        bot_m = ((sub - bot_ref).abs().max(dim=2).values <= 6).float().mean(dim=1) >= 0.96
        tb_np = torch.stack([top_m, bot_m], dim=0).cpu().numpy()
        tb_max = torch.stack([top_ref.max(), bot_ref.max()]).cpu().tolist()
        return tb_np[0], tb_np[1], int(tb_max[0]), int(tb_max[1])

    return _finalize_outer_crop(
        H, W, Hs, Ws, det_stride,
        lr_np[0], lr_np[1], int(lr_max[0]), int(lr_max[1]),
        _row_scan,
    )


class TemporalCropStabilizer:
    """
    Prevents dark scenes or fade-to-blacks near the edges of a 16:9 / 4:3 / 9:16 video
    from shrinking the detected video rectangle, while expanding back immediately when
    bright content appears.
    """

    def __init__(self, shrink_hold_frames=60, expand_confirm_frames=2, deadband_px=6):
        self.shrink_hold_frames = shrink_hold_frames
        self.expand_confirm_frames = expand_confirm_frames
        self.deadband_px = deadband_px
        self.reset()

    def reset(self):
        self.frame_wh = None
        self.box = None
        self._shrink_cand = None
        self._shrink_count = 0
        self._expand_cand = None
        self._expand_count = 0

    def update(self, raw_crop, w_in, h_in):
        x0, y0, x1, y1, all_dark = raw_crop
        if self.frame_wh != (w_in, h_in):
            self.reset()
            self.frame_wh = (w_in, h_in)

        if all_dark:
            return self.box if self.box is not None else (0, 0, w_in, h_in)

        if self.box is None:
            self.box = (x0, y0, x1, y1)
            return self.box

        ox0, oy0, ox1, oy1 = self.box

        # Snap tiny compression/stride wobble onto the current box
        if abs(x0 - ox0) <= self.deadband_px:
            x0 = ox0
        if abs(y0 - oy0) <= self.deadband_px:
            y0 = oy0
        if abs(x1 - ox1) <= self.deadband_px:
            x1 = ox1
        if abs(y1 - oy1) <= self.deadband_px:
            y1 = oy1

        # 1. Fast expansion whenever bright content shows outside the current crop
        needs_expand = (x0 < ox0) or (y0 < oy0) or (x1 > ox1) or (y1 > oy1)
        if needs_expand:
            exp_box = (min(ox0, x0), min(oy0, y0), max(ox1, x1), max(oy1, y1))
            if self._expand_cand is not None and max(
                abs(a - b) for a, b in zip(exp_box, self._expand_cand)
            ) <= 12:
                self._expand_count += 1
            else:
                self._expand_cand = exp_box
                self._expand_count = 1

            self._shrink_cand = None
            self._shrink_count = 0

            if self._expand_count >= self.expand_confirm_frames:
                self.box = exp_box
                self._expand_cand = None
                self._expand_count = 0
            return self.box

        self._expand_cand = None
        self._expand_count = 0

        # 2. Slow shrink only if the narrower aspect holds steadily (actual format switch)
        if (x0, y0, x1, y1) != self.box:
            cand = (x0, y0, x1, y1)
            if self._shrink_cand is not None and max(
                abs(a - b) for a, b in zip(cand, self._shrink_cand)
            ) <= 16:
                self._shrink_count += 1
            else:
                self._shrink_cand = cand
                self._shrink_count = 1

            if self._shrink_count >= self.shrink_hold_frames:
                self.box = cand
                self._shrink_cand = None
                self._shrink_count = 0
        else:
            self._shrink_cand = None
            self._shrink_count = 0

        return self.box


def _finalize_masonry_runs(
    H, W, Hs, Ws, det_stride, feed_y0, feed_y1,
    columns, bg_max, col_card_rows, std_fn
):
    zero_bounds = (0.0, 0.0, 0.0, 0.0)

    # Pure-black outer regions or single-column layouts belong to the outer cropper, not masonry
    if bg_max <= 4 or len(columns) < 2:
        return None

    # Validate that columns actually look like a multi-column CSS grid with narrow gutters
    max_internal_gap = max(48 // det_stride, int(0.05 * Ws))
    narrow_gaps = 0
    for i in range(len(columns) - 1):
        g = columns[i + 1][0] - columns[i][1]
        if 1 <= g <= max_internal_gap:
            narrow_gaps += 1
    if narrow_gaps == 0:
        return None

    slices = []
    min_card_h = max(24, 68 // det_stride)
    candidates = []
    cols_with_cards = set()

    for col_idx, (cx0, cx1, ix0, ix1, is_card_row) in enumerate(col_card_rows):
        if len(is_card_row) >= 3:
            is_card_row[1:-1] |= (is_card_row[:-2] & is_card_row[2:])

        runs = _find_runs(is_card_row, min_len=min_card_h)
        for ry0_rel, ry1_rel in runs:
            ry0 = feed_y0 + ry0_rel
            ry1 = feed_y0 + ry1_rel
            x0 = max(0, cx0 * det_stride)
            y0 = max(0, ry0 * det_stride)
            x1 = min(W, cx1 * det_stride)
            y1 = min(H, ry1 * det_stride)
            if (x1 - x0) >= 64 and (y1 - y0) >= 64:
                candidates.append((ry0, ry1, ix0, ix1, x0, y0, x1, y1, col_idx))

    if candidates:
        stds = std_fn(candidates)
        for (_, _, _, _, x0, y0, x1, y1, col_idx), p_std in zip(candidates, stds):
            if p_std >= 4.5:
                slices.append((x0, y0, x1, y1, col_idx))
                cols_with_cards.add(col_idx)

    if len(cols_with_cards) < 2 or len(slices) < 2:
        return None

    if len(slices) > MAX_MASONRY_SLICES:
        slices.sort(key=lambda s: (s[2] - s[0]) * (s[3] - s[1]), reverse=True)
        slices = slices[:MAX_MASONRY_SLICES]

    feed_bounds_uv = (
        max(0.0, (columns[0][0] * det_stride) / float(W)),
        max(0.0, (feed_y0 * det_stride) / float(H)),
        min(1.0, (columns[-1][1] * det_stride) / float(W)),
        min(1.0, (feed_y1 * det_stride) / float(H)),
    )
    return slices, "masonry", feed_bounds_uv


def detect_masonry_slices(bgr):
    """CPU masonry card detector (returns None if screen is not a multi-column masonry feed)."""
    H, W = bgr.shape[:2]
    det_stride = 2 if min(H, W) >= 480 else 1
    small = bgr[::det_stride, ::det_stride].astype(np.int16)
    Hs, Ws = small.shape[:2]

    y_scan0 = int(Hs * 0.16)
    y_scan1 = int(Hs * 0.88)
    if (y_scan1 - y_scan0) < 20:
        return None

    band = small[y_scan0:y_scan1]
    sub = band[::3]
    is_dark = sub.max(axis=2) <= 34
    is_vflat = np.abs(sub[1:] - sub[:-1]).max(axis=2) <= 3
    is_gutter_col = (is_dark[:-1] & is_vflat).mean(axis=0) >= 0.88

    gutter_cols = np.where(is_gutter_col)[0]
    if len(gutter_cols) == 0:
        return None

    sample_cols = gutter_cols[::max(1, len(gutter_cols) // 32)]
    bg_bgr = np.median(sub[:, sample_cols, :], axis=(0, 1)).astype(np.int16)
    if int(bg_bgr.max()) <= 4:
        return None
    is_bg = np.abs(small - bg_bgr).max(axis=2) <= 6

    min_col_w = max(36 // det_stride, int(0.06 * Ws))
    columns = _find_runs(~is_gutter_col, min_len=min_col_w)
    if len(columns) < 2:
        return None

    feed_y0, feed_y1 = 0, Hs
    gap_mask = np.zeros(Ws, dtype=bool)
    for i in range(len(columns) - 1):
        g0, g1 = columns[i][1], columns[i + 1][0]
        if g1 > g0:
            gap_mask[g0:g1] = True
    gap_xs = np.where(gap_mask)[0]
    if len(gap_xs) > 0:
        gutter_alive = is_bg[:, gap_xs].mean(axis=1) >= 0.55
        if len(gutter_alive) >= 6:
            stable = gutter_alive[:-2] & gutter_alive[1:-1] & gutter_alive[2:]
            alive_idx = np.where(stable)[0]
            if len(alive_idx) >= 8:
                feed_y0 = int(alive_idx[0])
                feed_y1 = min(Hs, int(alive_idx[-1]) + 3)

    col_card_rows = []
    for cx0, cx1 in columns:
        col_w = cx1 - cx0
        margin = min(8, max(1, col_w // 8))
        ix0 = cx0 + margin
        ix1 = cx1 - margin
        if ix1 <= ix0:
            continue
        sep_frac = is_bg[feed_y0:feed_y1, ix0:ix1].mean(axis=1)
        col_card_rows.append((cx0, cx1, ix0, ix1, sep_frac < 0.85))

    return _finalize_masonry_runs(
        H, W, Hs, Ws, det_stride, feed_y0, feed_y1,
        columns, int(bg_bgr.max()), col_card_rows,
        lambda cands: [float(small[r0:r1, x0:x1].std()) for (r0, r1, x0, x1, *_) in cands],
    )


def detect_masonry_slices_gpu(t_bgr):
    """GPU masonry card detector (returns None if screen is not a multi-column masonry feed)."""
    H, W = int(t_bgr.shape[0]), int(t_bgr.shape[1])
    det_stride = 2 if min(H, W) >= 480 else 1
    small = t_bgr[::det_stride, ::det_stride].to(torch.int16)
    Hs, Ws = int(small.shape[0]), int(small.shape[1])

    y_scan0 = int(Hs * 0.16)
    y_scan1 = int(Hs * 0.88)
    if (y_scan1 - y_scan0) < 20:
        return None

    band = small[y_scan0:y_scan1]
    sub = band[::3]
    is_dark = sub.max(dim=2).values <= 34
    is_vflat = (sub[1:] - sub[:-1]).abs().max(dim=2).values <= 3
    is_gutter_col = (is_dark[:-1] & is_vflat).float().mean(dim=0) >= 0.88

    gutter_cols = torch.nonzero(is_gutter_col, as_tuple=False).squeeze(1)
    if gutter_cols.numel() == 0:
        return None

    step = max(1, int(gutter_cols.numel()) // 32)
    sample_cols = gutter_cols[::step]
    bg_bgr = torch.median(sub[:, sample_cols, :].reshape(-1, 3).float(), dim=0).values.to(torch.int16)
    bg_max = int(bg_bgr.max().item())
    if bg_max <= 4:
        return None
    is_bg = (small - bg_bgr).abs().max(dim=2).values <= 6

    is_gutter_np = is_gutter_col.cpu().numpy()
    min_col_w = max(36 // det_stride, int(0.06 * Ws))
    columns = _find_runs(~is_gutter_np, min_len=min_col_w)
    if len(columns) < 2:
        return None

    feed_y0, feed_y1 = 0, Hs
    gap_mask = np.zeros(Ws, dtype=bool)
    for i in range(len(columns) - 1):
        g0, g1 = columns[i][1], columns[i + 1][0]
        if g1 > g0:
            gap_mask[g0:g1] = True
    gap_xs_np = np.where(gap_mask)[0]
    if len(gap_xs_np) > 0:
        gap_xs_t = torch.from_numpy(gap_xs_np).to(small.device)
        gutter_alive = (is_bg[:, gap_xs_t].float().mean(dim=1) >= 0.55).cpu().numpy()
        if len(gutter_alive) >= 6:
            stable = gutter_alive[:-2] & gutter_alive[1:-1] & gutter_alive[2:]
            alive_idx = np.where(stable)[0]
            if len(alive_idx) >= 8:
                feed_y0 = int(alive_idx[0])
                feed_y1 = min(Hs, int(alive_idx[-1]) + 3)

    valid_cols = []
    card_row_tensors = []
    for cx0, cx1 in columns:
        col_w = cx1 - cx0
        margin = min(8, max(1, col_w // 8))
        ix0 = cx0 + margin
        ix1 = cx1 - margin
        if ix1 <= ix0:
            continue
        valid_cols.append((cx0, cx1, ix0, ix1))
        card_row_tensors.append(is_bg[feed_y0:feed_y1, ix0:ix1].float().mean(dim=1) < 0.85)

    col_card_rows = []
    if card_row_tensors:
        stacked_np = torch.stack(card_row_tensors, dim=0).cpu().numpy()
        for idx, (cx0, cx1, ix0, ix1) in enumerate(valid_cols):
            col_card_rows.append((cx0, cx1, ix0, ix1, stacked_np[idx].copy()))

    def _gpu_stds(cands):
        small_f = small.float()
        std_t = torch.stack([small_f[r0:r1, x0:x1].std(unbiased=False) for (r0, r1, x0, x1, *_) in cands])
        return std_t.cpu().tolist()

    return _finalize_masonry_runs(
        H, W, Hs, Ws, det_stride, feed_y0, feed_y1,
        columns, bg_max, col_card_rows, _gpu_stds
    )


def _make_bezel_mask(h, w, device, ramp_px=6.0):
    rx = min(0.20, max(ramp_px / max(w, 1), 0.025))
    ry = min(0.20, max(ramp_px / max(h, 1), 0.025))
    xs = torch.linspace(0.0, 1.0, w, device=device, dtype=torch.float32)
    ys = torch.linspace(0.0, 1.0, h, device=device, dtype=torch.float32)
    ex = torch.clamp(xs / rx, 0.0, 1.0) * torch.clamp((1.0 - xs) / rx, 0.0, 1.0)
    ey = torch.clamp(ys / ry, 0.0, 1.0) * torch.clamp((1.0 - ys) / ry, 0.0, 1.0)
    ex = ex * ex * (3.0 - 2.0 * ex)
    ey = ey * ey * (3.0 - 2.0 * ey)
    return ey.view(1, 1, h, 1) * ex.view(1, 1, 1, w)


def _extract_scroll_strip_from_t_full(t_full_rgb, feed_bounds_uv, num_cols=48):
    _, _, h_in, w_in = t_full_rgb.shape
    fx0, fy0, fx1, fy1 = feed_bounds_uv
    y0 = max(0, min(h_in - 1, int(round(fy0 * h_in))))
    y1 = max(y0 + 1, min(h_in, int(round(fy1 * h_in))))
    x0 = max(0, min(w_in - 1, int(round(fx0 * w_in))))
    x1 = max(x0 + 1, min(w_in, int(round(fx1 * w_in))))

    h_band = y1 - y0
    if h_band < 48 or (x1 - x0) < 32:
        return None

    row_step = 2 if h_band > 800 else 1
    col_idx = torch.linspace(x0 + 4, x1 - 5, steps=num_cols, device=t_full_rgb.device).round().long()
    band = t_full_rgb[0, :, y0:y1:row_step, col_idx]
    luma = 0.299 * band[0] + 0.587 * band[1] + 0.114 * band[2]
    strip = luma.t().contiguous()

    return {
        "ref_strip": strip,
        "y0": y0,
        "y1": y1,
        "row_step": row_step,
        "h_in": h_in,
        "w_in": w_in,
        "col_idx_gpu": col_idx,
        "col_idx_np": col_idx.detach().cpu().numpy(),
    }


def _solve_scroll_curve(ref_strip, cur_strip, row_step, h_in):
    C, H_s = int(ref_strip.shape[0]), int(ref_strip.shape[1])
    if cur_strip.shape[1] != H_s:
        return 0.0
    M = min(40, max(4, H_s // 6))
    L_core = H_s - 2 * M
    if L_core < 24:
        return 0.0

    cur_core = cur_strip[:, M : M + L_core].unsqueeze(0)
    ref_1d = ref_strip.unsqueeze(0)

    cross = F.conv1d(ref_1d, cur_core)[0, 0]
    ref_sq_win = F.avg_pool1d(
        ref_1d.pow(2).sum(dim=1, keepdim=True), kernel_size=L_core, stride=1
    )[0, 0] * float(L_core)
    cur_sq_sum = cur_core.pow(2).sum()
    sse_curve = torch.clamp(ref_sq_win + cur_sq_sum - 2.0 * cross, min=0.0)
    vals = sse_curve.cpu().tolist()

    best_idx = int(min(range(len(vals)), key=vals.__getitem__))
    best_err = vals[best_idx]
    zero_err = vals[M]

    if (best_err / float(C * L_core)) > 0.025:
        return 0.0
    if best_idx == M or best_err > 0.85 * zero_err:
        return 0.0

    sub = 0.0
    if 0 < best_idx < len(vals) - 1:
        y_m, y_0, y_p = vals[best_idx - 1], vals[best_idx], vals[best_idx + 1]
        denom = 2.0 * (y_m - 2.0 * y_0 + y_p)
        if abs(denom) > 1e-8:
            sub = max(-0.5, min(0.5, (y_m - y_p) / denom))

    shift_bins = (best_idx - M) + sub
    if abs(shift_bins) < 0.25:
        return 0.0

    scroll_dy_uv = (shift_bins * row_step) / float(h_in)
    return float(max(-0.12, min(0.12, scroll_dy_uv)))


def estimate_scroll_dy_uv(bgra_frame, depth_meta):
    if bgra_frame is None or depth_meta is None:
        return 0.0
    strip_info = depth_meta.get("scroll_info")
    if strip_info is None:
        return 0.0

    ref_strip = strip_info["ref_strip"]
    H_full, W_full = bgra_frame.shape[:2]
    stride = 2 if H_full > 1200 else 1
    h_in = (H_full + stride - 1) // stride
    w_in = (W_full + stride - 1) // stride
    if h_in != strip_info["h_in"] or w_in != strip_info["w_in"]:
        return 0.0

    y0, y1, row_step = strip_info["y0"], strip_info["y1"], strip_info["row_step"]
    col_idx_full = strip_info["col_idx_np"] * stride
    bgr_strip = np.ascontiguousarray(
        bgra_frame[y0 * stride : y1 * stride : stride * row_step, col_idx_full, :3]
    )

    with torch.inference_mode():
        t_bgr = torch.from_numpy(bgr_strip).to("cuda", non_blocking=True).float()
        cur_luma = (0.114 * t_bgr[:, :, 0] + 0.587 * t_bgr[:, :, 1] + 0.299 * t_bgr[:, :, 2]).div_(255.0)
        cur_strip = cur_luma.t().contiguous()
        return _solve_scroll_curve(ref_strip, cur_strip, row_step, h_in)


def estimate_scroll_dy_uv_gpu(gpu_bgra, depth_meta):
    if gpu_bgra is None or depth_meta is None:
        return 0.0
    strip_info = depth_meta.get("scroll_info")
    if strip_info is None:
        return 0.0

    ref_strip = strip_info["ref_strip"]
    H_full, W_full = int(gpu_bgra.shape[0]), int(gpu_bgra.shape[1])
    stride = 2 if H_full > 1200 else 1
    h_in = (H_full + stride - 1) // stride
    w_in = (W_full + stride - 1) // stride
    if h_in != strip_info["h_in"] or w_in != strip_info["w_in"]:
        return 0.0

    y0, y1, row_step = strip_info["y0"], strip_info["y1"], strip_info["row_step"]
    col_idx_full = strip_info["col_idx_gpu"] * stride

    with torch.inference_mode():
        band = gpu_bgra[y0 * stride : y1 * stride : stride * row_step, col_idx_full, :3].float()
        cur_luma = (0.114 * band[:, :, 0] + 0.587 * band[:, :, 1] + 0.299 * band[:, :, 2]).div_(255.0)
        cur_strip = cur_luma.t().contiguous()
        return _solve_scroll_curve(ref_strip, cur_strip, row_step, h_in)


class DepthWorker:
    def __init__(
        self,
        model_path=DEFAULT_DEPTH_MODEL_PATH,
        preset_idx=1,
        slice_mode="masonry",
        max_depth_fps=45.0,
        preload=True,
        engine_mode="auto",
        trt_cache_dir=DEFAULT_TRT_CACHE_DIR,
        initial_frame_hw=None,
    ):
        self.model_path = model_path
        self.preset_idx = int(np.clip(preset_idx, 0, len(DEPTH_QUALITY_PRESETS) - 1))
        self.slice_mode = slice_mode
        self.max_depth_fps = float(max_depth_fps)
        self.engine_mode = engine_mode
        self.trt_cache_dir = trt_cache_dir
        self.initial_frame_hw = initial_frame_hw

        self.enabled = False
        self.output_on_gpu = False
        self.running = True
        self.model_ready = False
        self.model_loading = False
        self.model_error = None
        self.engine_backend_label = "Init"
        self._needs_frame = True

        self.in_lock = threading.Lock()
        self.pending_bgr = None
        self.pending_gpu_idx = None
        self.working_gpu_idx = None
        self.pending_seq = 0
        self._in_gpu_slots = [None, None, None]
        self._in_events = [None, None, None]
        self.frame_event = threading.Event()

        self.out_lock = threading.Lock()
        self.latest_depth = None
        self.latest_depth_event = None
        self.latest_is_gpu = False
        self.latest_size = (640, 360)
        self.latest_meta = None
        self.depth_fps = 0.0
        self.last_slice_count = 0
        self.last_layout_kind = "full"

        self.use_trt = False
        self.trt_manager = None
        self.infer_stream = None
        self.model = None
        self.mean = None
        self.std = None
        self._q_levels = None
        self._reset_cache_flag = False
        self._crop_stabilizer = TemporalCropStabilizer()
        self._thread = None

        if preload:
            self._ensure_thread_started()

    def _ensure_thread_started(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def set_enabled(self, flag):
        flag = bool(flag)
        if flag and not self.enabled:
            self._needs_frame = True
        self.enabled = flag
        if flag:
            self._ensure_thread_started()
            self.frame_event.set()

    def set_output_gpu(self, flag):
        self.output_on_gpu = bool(flag)

    def set_preset(self, preset_idx):
        idx = int(np.clip(preset_idx, 0, len(DEPTH_QUALITY_PRESETS) - 1))
        if idx != self.preset_idx:
            self.preset_idx = idx
            self._reset_cache_flag = True
            self._needs_frame = True
            self.frame_event.set()

    def set_slice_mode(self, slice_mode):
        if slice_mode != self.slice_mode:
            self.slice_mode = slice_mode
            self._reset_cache_flag = True
            self._needs_frame = True
            self.frame_event.set()

    def needs_initial_frame(self):
        return self.enabled and self._needs_frame

    def submit_frame(self, bgra_frame, frame_seq=0):
        if not self.enabled or bgra_frame is None:
            return
        self._ensure_thread_started()
        h = bgra_frame.shape[0]
        stride = 2 if h > 1200 else 1
        small_bgr = np.ascontiguousarray(bgra_frame[::stride, ::stride, :3])
        with self.in_lock:
            self.pending_bgr = small_bgr
            self.pending_gpu_idx = None
            self.pending_seq = frame_seq
            self._needs_frame = False
        self.frame_event.set()

    def submit_gpu_frame(self, gpu_bgra, cap_event=None, frame_seq=0):
        if not self.enabled or gpu_bgra is None:
            return
        self._ensure_thread_started()
        if not torch.cuda.is_available():
            return

        stream = torch.cuda.current_stream()
        if cap_event is not None:
            stream.wait_event(cap_event)

        h = int(gpu_bgra.shape[0])
        stride = 2 if h > 1200 else 1
        down_view = gpu_bgra[::stride, ::stride, :3]
        th, tw = int(down_view.shape[0]), int(down_view.shape[1])

        with self.in_lock:
            free_idx = next(i for i in (0, 1, 2) if i != self.working_gpu_idx and i != self.pending_gpu_idx)

        slot = self._in_gpu_slots[free_idx]
        if slot is None or slot.shape != (th, tw, 3):
            slot = torch.empty((th, tw, 3), dtype=torch.uint8, device="cuda")
            self._in_gpu_slots[free_idx] = slot
            self._in_events[free_idx] = torch.cuda.Event()

        slot.copy_(down_view)
        self._in_events[free_idx].record(stream)

        with self.in_lock:
            self.pending_gpu_idx = free_idx
            self.pending_bgr = None
            self.pending_seq = frame_seq
            self._needs_frame = False
        self.frame_event.set()

    def consume_latest(self):
        with self.out_lock:
            d = self.latest_depth
            ev = self.latest_depth_event
            is_gpu = self.latest_is_gpu
            meta = self.latest_meta
            self.latest_depth = None
            self.latest_depth_event = None
            return d, ev, self.latest_size, meta, is_gpu

    def _load_model(self):
        self.model_loading = True
        try:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA GPU is required for real-time Depth Anything V2.")

            torch.cuda.set_device(0)
            low_pri = max(torch.cuda.Stream.priority_range())
            self.infer_stream = torch.cuda.Stream(priority=low_pri)
            self._q_levels = torch.tensor([0.02, 0.98], device="cuda", dtype=torch.float32)

            want_trt = (self.engine_mode == "trt") or (self.engine_mode == "auto" and HAS_TENSORRT)
            if self.engine_mode == "trt" and not HAS_TENSORRT:
                raise RuntimeError("Requested --depth-engine trt, but tensorrt is not installed.")

            if want_trt:
                try:
                    self._init_trt_backend()
                    self.use_trt = True
                    self.model_ready = True
                    self.model_error = None
                    self._needs_frame = True
                    return
                except Exception as e:
                    if self.engine_mode == "trt":
                        raise
                    print(f"[TRT] Falling back to PyTorch FP16 ({e})")

            self._init_pytorch_backend()
            self.use_trt = False
            self.model_ready = True
            self.model_error = None
            self._needs_frame = True
        except Exception as e:
            self.model_error = str(e)
            print(f"DepthWorker initialization error: {e}")
        finally:
            self.model_loading = False

    def _init_trt_backend(self):
        mean, std = load_image_norm_stats(self.model_path)
        self.mean = torch.tensor(mean, device="cuda", dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device="cuda", dtype=torch.float32).view(1, 3, 1, 1)

        self.trt_manager = TrtDepthEngineManager(
            self.model_path,
            cache_dir=self.trt_cache_dir,
            fp16=True,
            status_cb=lambda msg: setattr(self, "engine_backend_label", msg),
        )
        self.trt_manager.ensure_preset(self.preset_idx, frame_wh=self.initial_frame_hw, keep_only_active=True)
        self.engine_backend_label = "TRT"
        print("Depth Anything V2 TensorRT FP16 ready on low-priority CUDA stream.")

    def _init_pytorch_backend(self):
        from transformers import AutoImageProcessor

        self.engine_backend_label = "PT-Load"
        path = self.model_path
        use_local = os.path.exists(path)
        if not use_local and os.path.isabs(path):
            print(f"Local model path '{path}' not found; falling back to '{FALLBACK_DEPTH_MODEL_ID}'.")
            path = FALLBACK_DEPTH_MODEL_ID

        print(f"Loading Depth Anything V2 (PyTorch FP16): {path} ...")
        try:
            model = self._from_pretrained(path, local_only=use_local)
            processor = AutoImageProcessor.from_pretrained(path, local_files_only=use_local)
        except OSError:
            print("Downloading Depth Anything V2 model from Hugging Face...")
            model = self._from_pretrained(path, local_only=False)
            processor = AutoImageProcessor.from_pretrained(path)

        self.model = model.to("cuda").eval()
        mean = getattr(processor, "image_mean", [0.485, 0.456, 0.406])
        std = getattr(processor, "image_std", [0.229, 0.224, 0.225])
        self.mean = torch.tensor(mean, device="cuda", dtype=torch.float16).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device="cuda", dtype=torch.float16).view(1, 3, 1, 1)

        with torch.inference_mode(), torch.cuda.stream(self.infer_stream):
            dummy = torch.zeros(1, 3, 294, 294, device="cuda", dtype=torch.float16)
            _ = self.model(pixel_values=dummy)
            self.infer_stream.synchronize()

        self.engine_backend_label = "PT"
        print("Depth Anything V2 PyTorch FP16 ready on low-priority CUDA stream.")

    @staticmethod
    def _from_pretrained(path, local_only):
        from transformers import AutoModelForDepthEstimation

        kwargs = {"local_files_only": local_only}
        try:
            return AutoModelForDepthEstimation.from_pretrained(path, dtype=torch.float16, **kwargs)
        except TypeError:
            return AutoModelForDepthEstimation.from_pretrained(path, torch_dtype=torch.float16, **kwargs)

    def _pick_bucket(self, slice_w, slice_h, num_slices):
        _, buckets, full_max_side = DEPTH_QUALITY_PRESETS[self.preset_idx]
        if num_slices <= 1:
            if self.use_trt and self.trt_manager is not None:
                best = self.trt_manager.best_loaded_bucket(slice_w, slice_h)
                if best is not None:
                    return best
            bw, bh = compute_full_bucket_hw(slice_w, slice_h, full_max_side)
            return bw, bh, 1
        aspect = slice_w / float(max(slice_h, 1))
        if aspect < 0.82:
            return buckets[0][0], buckets[0][1], 24
        if aspect <= 1.22:
            return buckets[1][0], buckets[1][1], 24
        return buckets[2][0], buckets[2][1], 24

    def _select_slices(self, t_gpu, bgr_cpu, w_in, h_in):
        zero_bounds = (0.0, 0.0, 0.0, 0.0)
        if self.slice_mode == "full":
            self._crop_stabilizer.reset()
            return [(0, 0, w_in, h_in, 0)], "full", zero_bounds

        if self.slice_mode == "masonry":
            masonry_res = (
                detect_masonry_slices_gpu(t_gpu)
                if t_gpu is not None
                else detect_masonry_slices(bgr_cpu)
            )
            if masonry_res is not None:
                self._crop_stabilizer.reset()
                return masonry_res

        raw_crop = (
            detect_outer_video_crop_gpu(t_gpu)
            if t_gpu is not None
            else detect_outer_video_crop(bgr_cpu)
        )
        cx0, cy0, cx1, cy1 = self._crop_stabilizer.update(raw_crop, w_in, h_in)
        is_cropped = (cx0 > 0 or cy0 > 0 or cx1 < w_in or cy1 < h_in)
        kind = "crop" if is_cropped else "full"
        return [(cx0, cy0, cx1, cy1, 0)], kind, zero_bounds

    def _run(self):
        self._load_model()
        if not self.model_ready:
            return

        torch.cuda.set_device(0)
        slice_cache = []
        prev_boxes = None
        last_infer_t = 0.0

        while self.running:
            self.frame_event.wait(timeout=0.1)
            self.frame_event.clear()
            if not self.running or not self.enabled:
                continue

            if self.max_depth_fps > 0.0:
                dt = time.perf_counter() - last_infer_t
                min_dt = 1.0 / self.max_depth_fps
                if dt < min_dt:
                    time.sleep(min_dt - dt)

            with self.in_lock:
                gpu_idx = self.pending_gpu_idx
                bgr_cpu = self.pending_bgr
                frame_seq = self.pending_seq
                self.pending_gpu_idx = None
                self.pending_bgr = None
                self.working_gpu_idx = gpu_idx

            if gpu_idx is None and bgr_cpu is None:
                continue

            try:
                t0 = time.perf_counter()

                if gpu_idx is not None:
                    t_bgr_gpu = self._in_gpu_slots[gpu_idx]
                    in_ev = self._in_events[gpu_idx]
                    h_in, w_in = int(t_bgr_gpu.shape[0]), int(t_bgr_gpu.shape[1])
                else:
                    in_ev = None
                    h_in, w_in = bgr_cpu.shape[:2]

                if self._reset_cache_flag:
                    slice_cache = []
                    prev_boxes = None
                    self._crop_stabilizer.reset()
                    self._reset_cache_flag = False
                    if self.use_trt and self.trt_manager is not None:
                        ref_hw = self.initial_frame_hw if self.initial_frame_hw is not None else (w_in, h_in)
                        self.trt_manager.ensure_preset(
                            self.preset_idx, frame_wh=ref_hw, keep_only_active=True
                        )

                max_dim = max(w_in, h_in)
                target_max = min(CANVAS_MAX_SIDE, max_dim)
                c_scale = target_max / float(max_dim)
                canvas_w = max(64, int(round(w_in * c_scale)))
                canvas_h = max(64, int(round(h_in * c_scale)))

                with torch.inference_mode(), torch.cuda.stream(self.infer_stream):
                    if gpu_idx is not None:
                        if in_ev is not None:
                            self.infer_stream.wait_event(in_ev)
                        t_gpu = t_bgr_gpu
                        slices, layout_kind, feed_bounds_uv = self._select_slices(t_gpu, None, w_in, h_in)
                    else:
                        slices, layout_kind, feed_bounds_uv = self._select_slices(None, bgr_cpu, w_in, h_in)
                        t_gpu = torch.from_numpy(bgr_cpu).to("cuda", non_blocking=True)

                    t_full_rgb = t_gpu[:, :, [2, 1, 0]].permute(2, 0, 1).unsqueeze(0).float().div_(255.0)

                    scroll_info = None
                    if layout_kind == "masonry":
                        scroll_info = _extract_scroll_strip_from_t_full(t_full_rgb, feed_bounds_uv)

                    num_slices = len(slices)
                    used_prev = set()
                    prepped = []
                    mad_tensors = []
                    mad_indices = []

                    for idx, (x0, y0, x1, y1, col_idx) in enumerate(slices):
                        sw, sh = x1 - x0, y1 - y0
                        bw, bh, max_b = self._pick_bucket(sw, sh, num_slices)
                        bucket_key = (bw, bh, max_b)

                        fit_scale = min(bw / float(sw), bh / float(sh))
                        rw = max(8, min(bw, int(round(sw * fit_scale))))
                        rh = max(8, min(bh, int(round(sh * fit_scale))))
                        pad_l = (bw - rw) // 2
                        pad_r = bw - rw - pad_l
                        pad_t = (bh - rh) // 2
                        pad_b = bh - rh - pad_t

                        crop = t_full_rgb[:, :, y0:y1, x0:x1]
                        t_fit = F.interpolate(
                            crop, size=(rh, rw), mode="bilinear", align_corners=False, antialias=True
                        )
                        if pad_l or pad_r or pad_t or pad_b:
                            t_pad = F.pad(t_fit, (pad_l, pad_r, pad_t, pad_b), mode="replicate")
                        else:
                            t_pad = t_fit
                        t_res_h = t_pad.half()

                        best_p_idx = None
                        best_dist = 1e9
                        cy = 0.5 * (y0 + y1)
                        for p_i, p in enumerate(slice_cache):
                            if p_i in used_prev:
                                continue
                            if p["bucket_key"] != bucket_key:
                                continue
                            if abs(p["x0"] - x0) > 10 or abs(p["x1"] - x1) > 10:
                                continue
                            if abs((p["y1"] - p["y0"]) - sh) > 8:
                                continue
                            dist = abs(0.5 * (p["y0"] + p["y1"]) - cy)
                            if dist <= 0.25 * h_in and dist < best_dist:
                                best_dist = dist
                                best_p_idx = p_i

                        cand = None
                        if best_p_idx is not None:
                            used_prev.add(best_p_idx)
                            cand = slice_cache[best_p_idx]
                            mad_tensors.append((t_res_h - cand["ref_rgb"]).abs().mean())
                            mad_indices.append(idx)

                        prepped.append({
                            "idx": idx,
                            "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                            "col_idx": col_idx,
                            "bucket_key": bucket_key,
                            "rw": rw, "rh": rh,
                            "pad_l": pad_l, "pad_t": pad_t,
                            "t_res_h": t_res_h,
                            "cand": cand,
                            "mad": 1.0,
                        })

                    if mad_tensors:
                        mad_vals = torch.stack(mad_tensors).cpu().tolist()
                        for p_idx, m_val in zip(mad_indices, mad_vals):
                            prepped[p_idx]["mad"] = m_val

                    new_cache = []
                    buckets_to_infer = {}
                    slice_results = [None] * num_slices
                    inferred_count = 0

                    for item in prepped:
                        cand = item["cand"]
                        mad = item["mad"]
                        matched = cand if (cand is not None and mad < 0.11) else None

                        if (
                            matched is not None
                            and mad < 0.0020
                            and abs(matched["y0"] - item["y0"]) <= 2
                            and abs(matched["y1"] - item["y1"]) <= 2
                            and abs(matched["x0"] - item["x0"]) <= 2
                            and abs(matched["x1"] - item["x1"]) <= 2
                            and abs(matched["rw"] - item["rw"]) <= 2
                            and abs(matched["rh"] - item["rh"]) <= 2
                        ):
                            entry = {
                                "x0": item["x0"], "y0": item["y0"], "x1": item["x1"], "y1": item["y1"],
                                "col_idx": item["col_idx"],
                                "bucket_key": item["bucket_key"],
                                "rw": matched["rw"], "rh": matched["rh"],
                                "pad_l": matched["pad_l"], "pad_t": matched["pad_t"],
                                "ref_rgb": matched["ref_rgb"],
                                "ema_min": matched["ema_min"],
                                "ema_max": matched["ema_max"],
                                "ema_depth": matched["ema_depth"],
                            }
                            slice_results[item["idx"]] = entry
                            new_cache.append(entry)
                        else:
                            item["matched"] = matched
                            buckets_to_infer.setdefault(item["bucket_key"], []).append(item)

                    for (bw, bh, max_b), jobs in buckets_to_infer.items():
                        batch_rgb = torch.cat([j["t_res_h"] for j in jobs], dim=0)
                        if self.use_trt:
                            batch_x = (batch_rgb.float() - self.mean) / self.std
                            runner = self.trt_manager.get_runner(bw, bh, max_b, allow_build=False)
                            preds = runner.infer(batch_x, self.infer_stream)
                        else:
                            batch_x = (batch_rgb - self.mean) / self.std
                            preds = self.model(pixel_values=batch_x).predicted_depth.float().unsqueeze(1)

                        if preds.shape[-2:] != (bh, bw):
                            preds = F.interpolate(preds, size=(bh, bw), mode="bilinear", align_corners=False)
                        inferred_count += len(jobs)

                        q_list = []
                        prev_min_list = []
                        prev_max_list = []
                        prev_rgb_list = []
                        prev_depth_list = []
                        has_match_list = []

                        for b_i, job in enumerate(jobs):
                            pt, pl, rh, rw = job["pad_t"], job["pad_l"], job["rh"], job["rw"]
                            active = preds[b_i, 0, pt : pt + rh, pl : pl + rw].reshape(-1)[::4]
                            q_list.append(torch.quantile(active, self._q_levels))

                            m = job["matched"]
                            if m is not None:
                                has_match_list.append(True)
                                prev_min_list.append(m["ema_min"])
                                prev_max_list.append(m["ema_max"])
                                prev_rgb_list.append(m["ref_rgb"])
                                prev_depth_list.append(m["ema_depth"])
                            else:
                                has_match_list.append(False)
                                prev_min_list.append(q_list[-1][0].view(1, 1, 1, 1))
                                prev_max_list.append(q_list[-1][1].view(1, 1, 1, 1))
                                prev_rgb_list.append(job["t_res_h"])
                                prev_depth_list.append(torch.zeros((1, 1, bh, bw), device="cuda", dtype=torch.float32))

                        qs = torch.stack(q_list, dim=0)
                        q_low = qs[:, 0].view(-1, 1, 1, 1)
                        q_high = qs[:, 1].view(-1, 1, 1, 1)

                        has_match = torch.tensor(has_match_list, device="cuda", dtype=torch.bool).view(-1, 1, 1, 1)
                        prev_min = torch.cat(prev_min_list, dim=0)
                        prev_max = torch.cat(prev_max_list, dim=0)
                        prev_rgb = torch.cat(prev_rgb_list, dim=0)
                        prev_depth = torch.cat(prev_depth_list, dim=0)

                        ema_min = torch.where(has_match, 0.20 * q_low + 0.80 * prev_min, q_low)
                        ema_max = torch.where(has_match, 0.20 * q_high + 0.80 * prev_max, q_high)
                        span = torch.clamp(ema_max - ema_min, min=1e-4)
                        d_norm = torch.clamp((preds - ema_min) / span, 0.0, 1.0)

                        diff_rgb = (batch_rgb.float() - prev_rgb.float()).abs().mean(dim=1, keepdim=True)
                        alpha = torch.clamp(0.12 + 4.0 * diff_rgb, 0.12, 0.85)
                        ema_depth = torch.where(has_match, alpha * d_norm + (1.0 - alpha) * prev_depth, d_norm)

                        for b_i, job in enumerate(jobs):
                            entry = {
                                "x0": job["x0"], "y0": job["y0"], "x1": job["x1"], "y1": job["y1"],
                                "col_idx": job["col_idx"],
                                "bucket_key": job["bucket_key"],
                                "rw": job["rw"], "rh": job["rh"],
                                "pad_l": job["pad_l"], "pad_t": job["pad_t"],
                                "ref_rgb": job["t_res_h"],
                                "ema_min": ema_min[b_i : b_i + 1],
                                "ema_max": ema_max[b_i : b_i + 1],
                                "ema_depth": ema_depth[b_i : b_i + 1],
                            }
                            slice_results[job["idx"]] = entry
                            new_cache.append(entry)

                    slice_cache = new_cache
                    curr_boxes = [(x0, y0, x1, y1) for (x0, y0, x1, y1, _) in slices]

                    if inferred_count == 0 and prev_boxes == curr_boxes:
                        self.last_slice_count = num_slices
                        self.last_layout_kind = layout_kind
                        self.infer_stream.synchronize()
                        with self.out_lock:
                            self.latest_meta = {
                                "frame_seq": frame_seq,
                                "feed_bounds_uv": feed_bounds_uv,
                                "layout_kind": layout_kind,
                                "scroll_info": scroll_info,
                            }
                        continue
                    prev_boxes = curr_boxes

                    canvas = torch.full((1, 1, canvas_h, canvas_w), 0.5, device="cuda", dtype=torch.float32)
                    for res in slice_results:
                        if res is None:
                            continue
                        cx0 = max(0, int(round(res["x0"] * canvas_w / float(w_in))))
                        cy0 = max(0, int(round(res["y0"] * canvas_h / float(h_in))))
                        cx1 = min(canvas_w, int(round(res["x1"] * canvas_w / float(w_in))))
                        cy1 = min(canvas_h, int(round(res["y1"] * canvas_h / float(h_in))))
                        cw = cx1 - cx0
                        ch = cy1 - cy0
                        if cw < 8 or ch < 8:
                            continue

                        pt, pl, rh, rw = res["pad_t"], res["pad_l"], res["rh"], res["rw"]
                        active_depth = res["ema_depth"][:, :, pt : pt + rh, pl : pl + rw]
                        d_tile = F.interpolate(active_depth, size=(ch, cw), mode="bilinear", align_corners=False)
                        bezel = _make_bezel_mask(ch, cw, canvas.device, ramp_px=6.0)
                        canvas[:, :, cy0:cy1, cx0:cx1] = 0.5 + (d_tile - 0.5) * bezel

                    if self.output_on_gpu:
                        depth_out = canvas[0, 0].half().contiguous()
                        out_ev = torch.cuda.Event()
                        out_ev.record(self.infer_stream)
                        out_ev.synchronize()
                        is_gpu_out = True
                    else:
                        depth_out = canvas[0, 0].half().cpu().numpy()
                        out_ev = None
                        is_gpu_out = False

                last_infer_t = time.perf_counter()
                dt_ms = (last_infer_t - t0) * 1000.0
                self.depth_fps = 1000.0 / max(dt_ms, 0.1)
                self.last_slice_count = num_slices
                self.last_layout_kind = layout_kind

                meta = {
                    "frame_seq": frame_seq,
                    "feed_bounds_uv": feed_bounds_uv,
                    "layout_kind": layout_kind,
                    "scroll_info": scroll_info,
                }
                with self.out_lock:
                    self.latest_depth = depth_out
                    self.latest_depth_event = out_ev
                    self.latest_is_gpu = is_gpu_out
                    self.latest_size = (canvas_w, canvas_h)
                    self.latest_meta = meta
            except Exception as e:
                print(f"[DepthWorker] Error during inference cycle: {e}")
                traceback.print_exc()
                time.sleep(0.05)
            finally:
                with self.in_lock:
                    self.working_gpu_idx = None

    def stop(self):
        self.running = False
        self.frame_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self.trt_manager is not None:
            self.trt_manager.release()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()