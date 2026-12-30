import argparse
import csv
from datetime import datetime, timedelta, timezone
import glob
import math
import os
import urllib.request
import cv2
import numpy as np
import onnxruntime as ort

MODEL_URL = "https://huggingface.co/JianyuanWang/skyseg/resolve/main/skyseg.onnx"
MODEL_PATH = "skyseg.onnx"
OUT_PATH = "out"
WARM_OUT_PATH = os.path.join(OUT_PATH, "warm")
SUN_OUT_PATH = os.path.join(OUT_PATH, "sun")
VIDEO_OUT_PATH = os.path.join(OUT_PATH, "video")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

COLORMAPS = {
    "viridis": cv2.COLORMAP_VIRIDIS,  # Dark Purple -> Blue -> Teal -> Green -> Bright Yellow (default)
    "inferno": cv2.COLORMAP_INFERNO,  # Black -> Purple -> Red -> Orange -> Pale Yellow
    "magma": cv2.COLORMAP_MAGMA,      # Black -> Purple -> Magenta -> Peach -> White-Yellow
    "turbo": cv2.COLORMAP_TURBO,      # Blue -> Cyan -> Green -> Yellow -> Deep Red
    "hot": cv2.COLORMAP_HOT,          # Black -> Red -> Yellow -> White
    "jet": cv2.COLORMAP_JET,          # Classic Blue -> Cyan -> Green -> Yellow -> Red
}

HOT_OUTLINE_COLORS = {
    "red": (0, 0, 255),        # Pure Red (absent from Viridis)
    "magenta": (255, 0, 255),  # Hot Magenta (absent from Viridis)
    "cyan": (255, 255, 0),     # Electric Cyan
    "orange": (0, 140, 255),   # Vivid Orange
    "white": (255, 255, 255),  # Crisp White
}

COMPASS_16 = [
    ("N", "North"),
    ("NNE", "North-Northeast"),
    ("NE", "Northeast"),
    ("ENE", "East-Northeast"),
    ("E", "East"),
    ("ESE", "East-Southeast"),
    ("SE", "Southeast"),
    ("SSE", "South-Southeast"),
    ("S", "South"),
    ("SSW", "South-Southwest"),
    ("SW", "Southwest"),
    ("WSW", "West-Southwest"),
    ("W", "West"),
    ("WNW", "West-Northwest"),
    ("NW", "Northwest"),
    ("NNW", "North-Northwest"),
]


# ---------------------------------------------------------------------------
# 1. Noise, Denoising & Sky/Ground Horizon Extraction
# ---------------------------------------------------------------------------

def add_gaussian_noise(image_bgr: np.ndarray, sigma: float, seed: int = 42) -> np.ndarray:
    if sigma <= 0:
        return image_bgr.copy()
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, image_bgr.shape).astype(np.float32)
    return np.clip(image_bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def clean_noisy_image(image_bgr: np.ndarray, method: str, strength: float) -> np.ndarray:
    if method == "none" or strength <= 0:
        return image_bgr.copy()

    if method == "nlm":
        return cv2.fastNlMeansDenoisingColored(
            image_bgr,
            None,
            h=float(strength),
            hColor=float(strength),
            templateWindowSize=7,
            searchWindowSize=21,
        )

    if method == "bilateral":
        sigma_val = float(strength) * 3.0
        return cv2.bilateralFilter(image_bgr, d=9, sigmaColor=sigma_val, sigmaSpace=sigma_val)

    if method == "median":
        ksize = max(3, int(round(strength / 5.0)) | 1)
        return cv2.medianBlur(image_bgr, ksize)

    if method == "gaussian":
        ksize = max(3, int(round(strength / 4.0)) | 1)
        return cv2.GaussianBlur(image_bgr, (ksize, ksize), 0)

    raise ValueError(f"Unsupported denoise method: {method}")


def get_sky_ground_masks(image_bgr: np.ndarray, session: ort.InferenceSession):
    orig_h, orig_w = image_bgr.shape[:2]

    resized = cv2.resize(image_bgr, (320, 320), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    tensor = ((rgb - mean) / std).transpose(2, 0, 1)[None, ...]

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    pred = session.run([output_name], {input_name: tensor})[0].squeeze()

    if pred.min() < 0.0 or pred.max() > 1.0:
        pred = 1.0 / (1.0 + np.exp(-pred))

    pred_full = cv2.resize(pred.astype(np.float32), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    # Adaptive fallback so sun-glared or steeply banked skies still segment cleanly
    raw_sky = np.zeros((orig_h, orig_w), dtype=np.uint8)
    min_pixels = int(orig_h * orig_w * 0.005)
    for thresh in (0.5, 0.25, 0.15):
        candidate = np.where(pred_full > thresh, 255, 0).astype(np.uint8)
        if np.count_nonzero(candidate) >= min_pixels:
            raw_sky = candidate
            break

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_sky)
    if num_labels > 1:
        largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        sky_mask = np.where(labels == largest_label, 255, 0).astype(np.uint8)
    else:
        sky_mask = raw_sky

    ground_mask = cv2.bitwise_not(sky_mask)
    return sky_mask, ground_mask


def find_horizon_endpoints_and_angle(sky_mask: np.ndarray):
    h, w = sky_mask.shape
    horizon_points = []
    horizon_y = np.full(w, h - 1, dtype=np.int32)

    for x in range(w):
        col = sky_mask[:, x]
        sky_ys = np.where(col == 255)[0]
        if len(sky_ys) > 0:
            y_bottom = int(sky_ys[-1])
            horizon_y[x] = y_bottom
            if len(sky_ys) < h and y_bottom < h - 1:
                horizon_points.append((x, y_bottom))

    # Fallback for steeply tilted horizons touching the bottom edge
    if len(horizon_points) < 2:
        ground_mask = cv2.bitwise_not(sky_mask)
        border = cv2.bitwise_and(cv2.dilate(sky_mask, np.ones((3, 3), np.uint8)), ground_mask)
        ys, xs = np.where(border > 0)
        if len(xs) >= 2:
            order = np.argsort(xs)
            horizon_points = [(int(xs[i]), int(ys[i])) for i in order]

    if len(horizon_points) < 2:
        raise ValueError("No sky-ground horizon boundary detected in this frame.")

    pts_arr = np.array(horizon_points, dtype=np.float64)
    xs_all = pts_arr[:, 0]
    ys_all = pts_arr[:, 1]

    # Trim outer 4% border columns so vertical edge leaks do not skew the horizon line
    margin_x = max(4.0, w * 0.04)
    interior = (xs_all >= margin_x) & (xs_all <= (w - 1 - margin_x))
    if np.count_nonzero(interior) >= 12:
        xs_fit = xs_all[interior]
        ys_fit = ys_all[interior]
    else:
        xs_fit = xs_all
        ys_fit = ys_all

    if len(xs_fit) >= 6 and (xs_fit.max() - xs_fit.min()) >= max(10.0, w * 0.10):
        # Iteratively Reweighted Least Squares (IRLS) line fit to reject foreground spikes
        weights = np.ones_like(xs_fit)
        scale_delta = max(6.0, h * 0.012)
        slope, intercept = 0.0, float(np.median(ys_fit))
        for _ in range(10):
            w_sum = float(np.sum(weights))
            if w_sum <= 1e-6:
                break
            mx = float(np.sum(weights * xs_fit) / w_sum)
            my = float(np.sum(weights * ys_fit) / w_sum)
            dx = xs_fit - mx
            dy = ys_fit - my
            denom = float(np.sum(weights * dx * dx))
            if denom <= 1e-6:
                slope = 0.0
                intercept = my
                break
            slope = float(np.sum(weights * dx * dy) / denom)
            intercept = my - slope * mx
            residuals = np.abs(ys_fit - (slope * xs_fit + intercept))
            weights = 1.0 / (1.0 + (residuals / scale_delta) ** 2)

        x_start = int(round(xs_all.min()))
        x_end = int(round(xs_all.max()))
        y_start = int(np.clip(round(slope * x_start + intercept), 0, h - 1))
        y_end = int(np.clip(round(slope * x_end + intercept), 0, h - 1))
        first_dot = (x_start, y_start)
        last_dot = (x_end, y_end)
    else:
        first_dot = (int(xs_all[0]), int(ys_all[0]))
        last_dot = (int(xs_all[-1]), int(ys_all[-1]))

    dx = last_dot[0] - first_dot[0]
    dy = last_dot[1] - first_dot[1]
    angle_deg = math.degrees(math.atan2(dy, dx))

    return first_dot, last_dot, angle_deg, horizon_y


def process_and_save_horizon(
    img: np.ndarray,
    prefix: str,
    session: ort.InferenceSession,
    out_dir: str,
    subtitle: str = "",
):
    sky_mask, ground_mask = get_sky_ground_masks(img, session)
    first_dot, last_dot, angle_deg, horizon_y = find_horizon_endpoints_and_angle(sky_mask)

    sky_only = cv2.bitwise_and(img, img, mask=sky_mask)
    ground_only = cv2.bitwise_and(img, img, mask=ground_mask)

    contour_preview = img.copy()
    contours, _ = cv2.findContours(sky_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(contour_preview, contours, -1, (0, 255, 0), 2)

    line_preview = img.copy()
    horiz_end = (last_dot[0], first_dot[1])
    cv2.line(line_preview, first_dot, horiz_end, (0, 255, 255), 2, lineType=cv2.LINE_AA)
    cv2.line(line_preview, first_dot, last_dot, (0, 0, 255), 3, lineType=cv2.LINE_AA)
    cv2.circle(line_preview, first_dot, 7, (255, 0, 0), -1)
    cv2.circle(line_preview, last_dot, 7, (255, 0, 0), -1)

    tag = f"[{prefix.upper()}{f' | {subtitle}' if subtitle else ''}] "
    label = f"{tag}Angle: {angle_deg:.2f} deg (abs: {abs(angle_deg):.2f} deg)"
    cv2.putText(line_preview, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(line_preview, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2, cv2.LINE_AA)

    cv2.imwrite(os.path.join(out_dir, f"{prefix}_sky_mask.png"), sky_mask)
    cv2.imwrite(os.path.join(out_dir, f"{prefix}_sky_only.jpg"), sky_only)
    cv2.imwrite(os.path.join(out_dir, f"{prefix}_ground_only.jpg"), ground_only)
    cv2.imwrite(os.path.join(out_dir, f"{prefix}_horizon_preview.jpg"), contour_preview)
    cv2.imwrite(os.path.join(out_dir, f"{prefix}_horizon_line_preview.jpg"), line_preview)

    angle_file = os.path.join(out_dir, f"{prefix}_horizon_angle.txt")
    with open(angle_file, "w", encoding="utf-8") as f:
        f.write(f"{angle_deg:.4f}\n")

    return first_dot, last_dot, angle_deg, sky_mask, sky_only, horizon_y


# ---------------------------------------------------------------------------
# 2. Sky-Only Warm Map (Optional Diagnostic Visualization)
# ---------------------------------------------------------------------------

def find_hottest_spot(
    image_bgr: np.ndarray,
    luminance: np.ndarray,
    top_pct: float = 5.0,
    valid_mask: np.ndarray | None = None,
):
    h, w = luminance.shape
    has_mask = valid_mask is not None and np.any(valid_mask == 255)

    if has_mask:
        valid_vals = luminance[valid_mask == 255]
        v_min = int(valid_vals.min())
        v_max = int(valid_vals.max())
        region_area = float(np.count_nonzero(valid_mask == 255))
        area_label = "of sky"
    else:
        v_min = int(luminance.min())
        v_max = int(luminance.max())
        region_area = float(h * w)
        area_label = "of frame"

    tolerance = max(2, int((v_max - v_min) * (top_pct / 100.0)))
    hot_thresh = max(v_min, v_max - tolerance)
    raw_hot_mask = np.where(luminance >= hot_thresh, 255, 0).astype(np.uint8)
    if has_mask:
        raw_hot_mask = cv2.bitwise_and(raw_hot_mask, valid_mask)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_hot_mask)

    cx, cy = w // 2, h // 2
    hot_area_px = 1
    cluster_mask = raw_hot_mask

    if num_labels > 1:
        best_label = 1
        best_key = (-1, -1.0)
        lum_f = luminance.astype(np.float32)

        for label_id in range(1, num_labels):
            x0 = int(stats[label_id, cv2.CC_STAT_LEFT])
            y0 = int(stats[label_id, cv2.CC_STAT_TOP])
            bw = int(stats[label_id, cv2.CC_STAT_WIDTH])
            bh = int(stats[label_id, cv2.CC_STAT_HEIGHT])

            sub_labels = labels[y0 : y0 + bh, x0 : x0 + bw]
            sub_lum = lum_f[y0 : y0 + bh, x0 : x0 + bw]
            vals = sub_lum[sub_labels == label_id]
            if len(vals) == 0:
                continue

            # Prioritize peak luminance first so compact saturated cores beat wide dimmer cloud rims
            cluster_peak = int(np.max(vals))
            energy = float(np.sum((vals - hot_thresh + 1.0) ** 2))
            key = (cluster_peak, energy)
            if key > best_key:
                best_key = key
                best_label = label_id

        raw_cluster_mask = np.where(labels == best_label, 255, 0).astype(np.uint8)
        hot_area_px = int(stats[best_label, cv2.CC_STAT_AREA])

        x0 = int(stats[best_label, cv2.CC_STAT_LEFT])
        y0 = int(stats[best_label, cv2.CC_STAT_TOP])
        bw = int(stats[best_label, cv2.CC_STAT_WIDTH])
        bh = int(stats[best_label, cv2.CC_STAT_HEIGHT])
        sub_mask = raw_cluster_mask[y0 : y0 + bh, x0 : x0 + bw]
        sub_lum = luminance[y0 : y0 + bh, x0 : x0 + bw]

        # Snap strictly to the true peak pixel inside the unclosed cluster
        ys, xs = np.where(sub_mask == 255)
        if len(xs) > 0:
            pix_vals = sub_lum[ys, xs]
            max_val = int(np.max(pix_vals))
            peak_idx = np.where(pix_vals == max_val)[0]
            if len(peak_idx) == 1:
                cx = x0 + int(xs[peak_idx[0]])
                cy = y0 + int(ys[peak_idx[0]])
            else:
                mean_x = float(np.mean(xs[peak_idx]))
                mean_y = float(np.mean(ys[peak_idx]))
                dists = (xs[peak_idx] - mean_x) ** 2 + (ys[peak_idx] - mean_y) ** 2
                chosen = peak_idx[int(np.argmin(dists))]
                cx = x0 + int(xs[chosen])
                cy = y0 + int(ys[chosen])

        close_k = max(3, (min(h, w) // 160) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
        cluster_mask = cv2.morphologyEx(raw_cluster_mask, cv2.MORPH_CLOSE, kernel)
        if has_mask:
            cluster_mask = cv2.bitwise_and(cluster_mask, valid_mask)

    b, g, r = [int(c) for c in image_bgr[cy, cx]]
    peak_lum = int(luminance[cy, cx])

    return {
        "center": (cx, cy),
        "v_min": v_min,
        "v_max": v_max,
        "peak_lum": peak_lum,
        "bright_pct": (peak_lum / 255.0) * 100.0,
        "x_pct": (cx / max(1, w - 1)) * 100.0,
        "y_pct": (cy / max(1, h - 1)) * 100.0,
        "area_px": hot_area_px,
        "area_pct": (hot_area_px / max(1.0, region_area)) * 100.0,
        "area_label": area_label,
        "rgb": (r, g, b),
        "cluster_mask": cluster_mask,
    }


def annotate_hottest_spot(
    canvas_bgr: np.ndarray,
    spot: dict,
    outline_bgr: tuple[int, int, int] = (0, 0, 255),
    fill_alpha: float = 0.25,
    extra_candidates: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    out = canvas_bgr.copy()
    h, w = out.shape[:2]
    cx, cy = spot["center"]
    scale_base = min(h, w)

    if fill_alpha > 0.0:
        tinted = out.copy()
        tinted[spot["cluster_mask"] == 255] = outline_bgr
        out = cv2.addWeighted(out, 1.0 - fill_alpha, tinted, fill_alpha, 0)

    contours, _ = cv2.findContours(spot["cluster_mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        line_thick = max(2, int(round(scale_base * 0.004)))
        cv2.drawContours(out, contours, -1, (0, 0, 0), line_thick + 3, lineType=cv2.LINE_AA)
        cv2.drawContours(out, contours, -1, outline_bgr, line_thick, lineType=cv2.LINE_AA)

    guide_overlay = out.copy()
    cv2.line(guide_overlay, (cx, 0), (cx, h - 1), (255, 255, 255), 1, lineType=cv2.LINE_AA)
    cv2.line(guide_overlay, (0, cy), (w - 1, cy), (255, 255, 255), 1, lineType=cv2.LINE_AA)
    out = cv2.addWeighted(out, 0.72, guide_overlay, 0.28, 0)

    r_outer = max(14, int(scale_base * 0.028))
    r_inner = max(5, int(scale_base * 0.010))
    tick = int(r_outer * 1.45)

    if extra_candidates:
        sec_idx = 2
        for cand_x, cand_y in extra_candidates:
            if math.hypot(cand_x - cx, cand_y - cy) <= r_outer * 1.2:
                continue
            r_sec = max(7, int(scale_base * 0.012))
            cv2.circle(out, (cand_x, cand_y), r_sec, (0, 0, 0), 3, lineType=cv2.LINE_AA)
            cv2.circle(out, (cand_x, cand_y), r_sec, (255, 255, 255), 1, lineType=cv2.LINE_AA)
            cv2.putText(
                out,
                f"C{sec_idx}",
                (cand_x + r_sec + 4, cand_y + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                out,
                f"C{sec_idx}",
                (cand_x + r_sec + 4, cand_y + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            sec_idx += 1

    cv2.circle(out, (cx, cy), r_outer, (0, 0, 0), 4, lineType=cv2.LINE_AA)
    cv2.circle(out, (cx, cy), r_inner, (0, 0, 0), 3, lineType=cv2.LINE_AA)
    cv2.line(out, (cx - tick, cy), (cx + tick, cy), (0, 0, 0), 3, lineType=cv2.LINE_AA)
    cv2.line(out, (cx, cy - tick), (cx, cy + tick), (0, 0, 0), 3, lineType=cv2.LINE_AA)

    cv2.circle(out, (cx, cy), r_outer, (255, 255, 255), 2, lineType=cv2.LINE_AA)
    cv2.circle(out, (cx, cy), r_inner, (255, 255, 255), 1, lineType=cv2.LINE_AA)
    cv2.line(out, (cx - tick, cy), (cx + tick, cy), (255, 255, 255), 1, lineType=cv2.LINE_AA)
    cv2.line(out, (cx, cy - tick), (cx, cy + tick), (255, 255, 255), 1, lineType=cv2.LINE_AA)
    cv2.circle(out, (cx, cy), 3, outline_bgr, -1, lineType=cv2.LINE_AA)

    r, g, b = spot["rgb"]
    lines = [
        "HOTTEST SKY ZONE (OUTLINED)",
        f"Center: ({cx}, {cy}) [{spot['x_pct']:.1f}%, {spot['y_pct']:.1f}%]",
        f"Luminance: {spot['peak_lum']}/255 ({spot['bright_pct']:.1f}%)",
        f"Hot Area: {spot['area_pct']:.2f}% {spot['area_label']}",
        f"Orig RGB: ({r}, {g}, {b})",
    ]

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.45, min(0.85, w / 1350.0))
    thickness = 1 if font_scale < 0.65 else 2
    pad = max(10, int(14 * font_scale))
    line_gap = max(6, int(10 * font_scale))

    text_sizes = [cv2.getTextSize(line, font, font_scale, thickness)[0] for line in lines]
    box_w = max(ts[0] for ts in text_sizes) + pad * 2
    line_h = max(ts[1] for ts in text_sizes)
    box_h = len(lines) * line_h + (len(lines) - 1) * line_gap + pad * 2

    offset = r_outer + max(18, int(scale_base * 0.03))
    box_x = (cx - offset - box_w) if cx > w * 0.58 else (cx + offset)
    box_y = (cy - offset - box_h) if cy > h * 0.65 else (cy + offset)

    box_x = int(np.clip(box_x, 10, max(10, w - box_w - 10)))
    box_y = int(np.clip(box_y, 10, max(10, h - box_h - 10)))

    anchor_x = box_x + box_w if box_x + box_w < cx else (box_x if box_x > cx else box_x + box_w // 2)
    anchor_y = box_y + box_h if box_y + box_h < cy else (box_y if box_y > cy else box_y + box_h // 2)
    cv2.line(out, (cx, cy), (anchor_x, anchor_y), (0, 0, 0), 3, lineType=cv2.LINE_AA)
    cv2.line(out, (cx, cy), (anchor_x, anchor_y), outline_bgr, 1, lineType=cv2.LINE_AA)

    card_overlay = out.copy()
    cv2.rectangle(card_overlay, (box_x, box_y), (box_x + box_w, box_y + box_h), (18, 18, 24), -1)
    out = cv2.addWeighted(out, 0.25, card_overlay, 0.75, 0)
    cv2.rectangle(out, (box_x, box_y), (box_x + box_w, box_y + box_h), outline_bgr, 2, lineType=cv2.LINE_AA)

    header_color = tuple(min(255, int(c * 0.85 + 70)) for c in outline_bgr)
    curr_y = box_y + pad + line_h
    for idx, line in enumerate(lines):
        color = header_color if idx == 0 else (245, 245, 245)
        cv2.putText(out, line, (box_x + pad, curr_y), font, font_scale, color, thickness, cv2.LINE_AA)
        curr_y += line_h + line_gap

    return out


def add_legend_bar(heatmap_bgr: np.ndarray, min_val: int, max_val: int, cmap: int) -> np.ndarray:
    h, w = heatmap_bgr.shape[:2]
    bar_h = max(44, int(h * 0.055))
    legend = np.zeros((bar_h, w, 3), dtype=np.uint8)

    pad_x = int(w * 0.16)
    grad_w = max(10, w - 2 * pad_x)
    grad_y1 = int(bar_h * 0.22)
    grad_y2 = int(bar_h * 0.62)

    gradient = np.linspace(0, 255, grad_w, dtype=np.uint8)[None, :]
    gradient_2d = np.repeat(gradient, grad_y2 - grad_y1, axis=0)
    legend[grad_y1:grad_y2, pad_x : pad_x + grad_w] = cv2.applyColorMap(gradient_2d, cmap)
    cv2.rectangle(legend, (pad_x, grad_y1), (pad_x + grad_w, grad_y2), (200, 200, 200), 1)

    font_scale = max(0.45, min(0.8, w / 1400.0))
    thickness = 1 if font_scale < 0.6 else 2
    text_y = int(bar_h * 0.55)

    cv2.putText(
        legend,
        f"Dark ({min_val})",
        (12, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (230, 150, 210),
        thickness,
        cv2.LINE_AA,
    )
    cv2.putText(
        legend,
        f"Bright ({max_val})",
        (pad_x + grad_w + 12, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (37, 231, 253),
        thickness,
        cv2.LINE_AA,
    )

    return np.vstack([heatmap_bgr, legend])


def create_multi_color_warm_map(
    image_bgr: np.ndarray,
    colormap_name: str = "viridis",
    normalize: bool = True,
    blend_alpha: float = 0.55,
    show_details: bool = True,
    hot_color_name: str = "red",
    hot_fill_alpha: float = 0.25,
    hot_top_pct: float = 5.0,
    valid_mask: np.ndarray | None = None,
    extra_candidates: list[tuple[int, int]] | None = None,
):
    luminance = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    spot = find_hottest_spot(image_bgr, luminance, top_pct=hot_top_pct, valid_mask=valid_mask)
    v_min, v_max = spot["v_min"], spot["v_max"]

    if normalize and v_max > v_min:
        scaled = np.clip(
            (luminance.astype(np.float32) - v_min) / (v_max - v_min) * 255.0, 0, 255
        ).astype(np.uint8)
    else:
        scaled = luminance

    cmap = COLORMAPS[colormap_name]
    warm_full = cv2.applyColorMap(scaled, cmap)

    if valid_mask is not None:
        warm_full[valid_mask == 0] = (0, 0, 0)

    overlay = cv2.addWeighted(image_bgr, 1.0 - blend_alpha, warm_full, blend_alpha, 0)

    if show_details:
        outline_bgr = HOT_OUTLINE_COLORS[hot_color_name]
        warm_full = annotate_hottest_spot(
            warm_full,
            spot,
            outline_bgr=outline_bgr,
            fill_alpha=hot_fill_alpha,
            extra_candidates=extra_candidates,
        )
        overlay = annotate_hottest_spot(
            overlay,
            spot,
            outline_bgr=outline_bgr,
            fill_alpha=hot_fill_alpha,
            extra_candidates=extra_candidates,
        )

    warm_full_labeled = add_legend_bar(warm_full, v_min, v_max, cmap)
    overlay_labeled = add_legend_bar(overlay, v_min, v_max, cmap)

    return warm_full_labeled, overlay_labeled, spot


# ---------------------------------------------------------------------------
# 3. Astronomical Solar Position & Physical Sun Verification
# ---------------------------------------------------------------------------

def compute_solar_position_deg(lat_deg: float, lon_deg: float, dt_utc: datetime) -> tuple[float, float]:
    """Returns (solar_elevation_deg, solar_azimuth_deg_clockwise_from_north)."""
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)
    else:
        dt_utc = dt_utc.astimezone(timezone.utc)

    year, month = dt_utc.year, dt_utc.month
    day_frac = (
        dt_utc.day
        + (dt_utc.hour + dt_utc.minute / 60.0 + dt_utc.second / 3600.0 + dt_utc.microsecond / 3_600_000_000.0)
        / 24.0
    )
    if month <= 2:
        year -= 1
        month += 12
    a = year // 100
    b = 2 - a + (a // 4)
    jd = int(365.25 * (year + 4716)) + int(30.6001 * (month + 1)) + day_frac + b - 1524.5
    t = (jd - 2451545.0) / 36525.0

    l0 = (280.46646 + t * (36000.76983 + 0.0003032 * t)) % 360.0
    m = 357.52911 + t * (35999.05029 - 0.0001537 * t)
    m_rad = math.radians(m)
    e = 0.016708634 - t * (0.000042037 + 0.0000001267 * t)

    c = (
        (1.914602 - t * (0.004817 + 0.000014 * t)) * math.sin(m_rad)
        + (0.019993 - 0.000101 * t) * math.sin(2.0 * m_rad)
        + 0.000289 * math.sin(3.0 * m_rad)
    )
    sun_true_lon = l0 + c
    omega = 125.04 - 1934.136 * t
    sun_app_lon = sun_true_lon - 0.00569 - 0.00478 * math.sin(math.radians(omega))

    obliq_mean = 23.0 + (26.0 + (21.448 - t * (46.8150 + t * (0.00059 - 0.001813 * t))) / 60.0) / 60.0
    obliq_corr = obliq_mean + 0.00256 * math.cos(math.radians(omega))

    decl_rad = math.asin(
        math.sin(math.radians(obliq_corr)) * math.sin(math.radians(sun_app_lon))
    )

    y = math.tan(math.radians(obliq_corr / 2.0)) ** 2
    l0_rad = math.radians(l0)
    eq_time = 4.0 * math.degrees(
        y * math.sin(2.0 * l0_rad)
        - 2.0 * e * math.sin(m_rad)
        + 4.0 * e * y * math.sin(m_rad) * math.cos(2.0 * l0_rad)
        - 0.5 * y * y * math.sin(4.0 * l0_rad)
        - 1.25 * e * e * math.sin(2.0 * m_rad)
    )

    minutes_utc = dt_utc.hour * 60.0 + dt_utc.minute + dt_utc.second / 60.0 + dt_utc.microsecond / 60_000_000.0
    true_solar_time = (minutes_utc + eq_time + 4.0 * lon_deg) % 1440.0
    hour_angle_deg = (
        (true_solar_time / 4.0 + 180.0)
        if (true_solar_time / 4.0) < 0
        else (true_solar_time / 4.0 - 180.0)
    )

    lat_rad = math.radians(lat_deg)
    ha_rad = math.radians(hour_angle_deg)
    sin_elev = (
        math.sin(lat_rad) * math.sin(decl_rad)
        + math.cos(lat_rad) * math.cos(decl_rad) * math.cos(ha_rad)
    )
    sin_elev = max(-1.0, min(1.0, sin_elev))
    elev_rad = math.asin(sin_elev)
    elev_deg = math.degrees(elev_rad)

    cos_elev = math.cos(elev_rad)
    cos_lat = math.cos(lat_rad)
    if abs(cos_elev) < 1e-7 or abs(cos_lat) < 1e-7:
        az_deg = 180.0 if lat_deg >= 0 else 0.0
    else:
        cos_az = (math.sin(decl_rad) - math.sin(lat_rad) * sin_elev) / (cos_lat * cos_elev)
        cos_az = max(-1.0, min(1.0, cos_az))
        az_from_north = math.degrees(math.acos(cos_az))
        if hour_angle_deg > 0:
            az_deg = (360.0 - az_from_north) % 360.0
        else:
            az_deg = az_from_north % 360.0

    return elev_deg, az_deg


def azimuth_to_compass(az_deg: float) -> tuple[str, str]:
    idx = int(((az_deg % 360.0) + 11.25) // 22.5) % 16
    return COMPASS_16[idx]


def _generate_sun_candidates(
    luminance: np.ndarray,
    sky_bool: np.ndarray,
    smooth_sky_broad: np.ndarray,
    smooth_sky_tight: np.ndarray,
) -> list[tuple[int, int]]:
    """
    Collects candidate sun centers across multiple spatial scales so compact
    cloud-peek saturated solar discs are never drowned out by wide horizon glows.
    """
    h, w = luminance.shape
    sky_mask_u8 = np.where(sky_bool, 255, 0).astype(np.uint8)
    sky_vals = luminance[sky_bool]
    v_max = int(sky_vals.max())

    raw_candidates: list[tuple[int, int]] = []
    snap_r = max(12, int(min(h, w) * 0.04))

    def snap_to_local_peak(px: int, py: int) -> tuple[int, int]:
        x1, x2 = max(0, px - snap_r), min(w, px + snap_r + 1)
        y1, y2 = max(0, py - snap_r), min(h, py + snap_r + 1)
        local_lum = luminance[y1:y2, x1:x2].copy()
        local_mask = sky_bool[y1:y2, x1:x2]
        local_lum[~local_mask] = 0
        _, _, _, max_loc = cv2.minMaxLoc(local_lum)
        return (x1 + max_loc[0], y1 + max_loc[1])

    # 1. Direct saturated / hottest sky clusters (catches both compact cloud-gap suns & wide blooms)
    hot_thresh = max(238, v_max - 8)
    hot_mask = np.where((luminance >= hot_thresh) & sky_bool, 255, 0).astype(np.uint8)
    close_k = max(3, (min(h, w) // 160) | 1)
    hot_mask = cv2.morphologyEx(
        hot_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k)),
    )
    hot_mask = cv2.bitwise_and(hot_mask, sky_mask_u8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(hot_mask)
    if num_labels > 1:
        lum_f = luminance.astype(np.float32)
        scored_clusters = []
        for label_id in range(1, num_labels):
            x0 = int(stats[label_id, cv2.CC_STAT_LEFT])
            y0 = int(stats[label_id, cv2.CC_STAT_TOP])
            bw = int(stats[label_id, cv2.CC_STAT_WIDTH])
            bh = int(stats[label_id, cv2.CC_STAT_HEIGHT])
            sub_labels = labels[y0 : y0 + bh, x0 : x0 + bw]
            sub_lum = lum_f[y0 : y0 + bh, x0 : x0 + bw]
            mask_c = sub_labels == label_id
            vals = sub_lum[mask_c]
            energy = float(np.sum((vals - hot_thresh + 1.0) ** 2))

            ys, xs = np.where(mask_c)
            weights = np.maximum(1.0, vals - hot_thresh + 1.0)
            cx_c = x0 + int(round(np.sum(xs * weights) / np.sum(weights)))
            cy_c = y0 + int(round(np.sum(ys * weights) / np.sum(weights)))
            if not sky_bool[cy_c, cx_c] and len(xs) > 0:
                best_idx = int(np.argmax(vals))
                cx_c = x0 + int(xs[best_idx])
                cy_c = y0 + int(ys[best_idx])
            scored_clusters.append((energy, (cx_c, cy_c)))

        scored_clusters.sort(key=lambda item: item[0], reverse=True)
        for _, pt in scored_clusters[:3]:
            raw_candidates.append(pt)

    # 2. Tight-scale smooth peak
    _, _, _, tight_loc = cv2.minMaxLoc(smooth_sky_tight)
    raw_candidates.append(snap_to_local_peak(tight_loc[0], tight_loc[1]))

    # 3. Broad-scale aureole peak (essential for heavily overcast/diffused suns and large blooms)
    _, _, _, broad_loc = cv2.minMaxLoc(smooth_sky_broad)
    raw_candidates.append(snap_to_local_peak(broad_loc[0], broad_loc[1]))

    # Deduplicate nearby candidates while keeping the brighter pixel if merged
    dedup_r = max(14, int(min(h, w) * 0.03))
    deduped: list[tuple[int, int]] = []
    for cx, cy in raw_candidates:
        merged = False
        for idx, (ex, ey) in enumerate(deduped):
            if math.hypot(cx - ex, cy - ey) <= dedup_r:
                if int(luminance[cy, cx]) > int(luminance[ey, ex]):
                    deduped[idx] = (cx, cy)
                merged = True
                break
        if not merged:
            deduped.append((cx, cy))

    return deduped


def _compute_astro_elevation_consistency(
    img_shape: tuple[int, ...],
    cx: int,
    cy: int,
    horizon_y: np.ndarray,
    solar_elevation_deg: float | None,
    first_dot: tuple[int, int] | None = None,
    horizon_angle_deg: float | None = None,
    user_hfov_deg: float | None = None,
) -> float:
    """
    Returns a multiplicative consistency weight in [0.10, 1.0] comparing the
    candidate's visual elevation above the horizon against solar_elevation_deg.
    """
    if solar_elevation_deg is None:
        return 1.0
    if solar_elevation_deg < -2.0:
        return 0.10
    if solar_elevation_deg < 2.0:
        return 0.85

    h, w = img_shape[:2]
    cx0, cy0 = w / 2.0, h / 2.0

    if first_dot is not None and horizon_angle_deg is not None:
        roll_rad = math.radians(horizon_angle_deg)
        cos_r, sin_r = math.cos(roll_rad), math.sin(roll_rad)
        dx_s = cx - cx0
        dy_s = cy - cy0
        u_s = dx_s * cos_r + dy_s * sin_r
        v_s_up = dx_s * sin_r - dy_s * cos_r

        dx_h = first_dot[0] - cx0
        dy_h = first_dot[1] - cy0
        h_up = dx_h * sin_r - dy_h * cos_r
        d_perp = v_s_up - h_up
    else:
        u_s = cx - cx0
        v_s_up = cy0 - cy
        h_up = cy0 - float(horizon_y[cx])
        d_perp = v_s_up - h_up

    if solar_elevation_deg > 4.0 and d_perp <= 4.0:
        return 0.30

    if user_hfov_deg is not None:
        hfov_clamped = float(np.clip(user_hfov_deg, 10.0, 175.0))
        f_px = (w / 2.0) / math.tan(math.radians(hfov_clamped / 2.0))
        y_w_sun = (f_px * d_perp) / math.sqrt(f_px * f_px + h_up * h_up)
        r_norm = math.sqrt(u_s * u_s + v_s_up * v_s_up + f_px * f_px)
        vis_elev_deg = math.degrees(math.asin(max(-1.0, min(1.0, y_w_sun / max(r_norm, 1e-5)))))
        elev_err = abs(vis_elev_deg - solar_elevation_deg)
        if elev_err <= 5.0:
            return 1.0
        return float(np.clip(1.0 - (elev_err - 5.0) / 18.0, 0.35, 1.0))

    # Unknown camera HFOV: check whether implied rectilinear HFOV is physically plausible
    # Scale minimum plausible HFOV by aspect ratio (portrait frames have narrower horizontal FOV)
    if first_dot is not None and horizon_angle_deg is not None and solar_elevation_deg >= 4.0:
        _, implied_hfov = solve_focal_length_from_sun_and_horizon(
            img_shape, first_dot, horizon_angle_deg, (cx, cy), solar_elevation_deg
        )
        if implied_hfov is None:
            return 0.45
        aspect_scale = min(1.0, float(w) / max(1.0, float(h)))
        min_plausible_hfov = max(18.0, 35.0 * aspect_scale)
        if min_plausible_hfov <= implied_hfov <= 120.0:
            return 1.0
        if implied_hfov > 120.0:
            return float(np.clip(1.0 - (implied_hfov - 120.0) / 45.0, 0.40, 1.0))
        return float(np.clip(1.0 - (min_plausible_hfov - implied_hfov) / 20.0, 0.45, 1.0))

    return 1.0


def _evaluate_sun_candidate(
    cx: int,
    cy: int,
    image_bgr: np.ndarray,
    luminance: np.ndarray,
    saturation: np.ndarray,
    sky_bool: np.ndarray,
    sky_pixel_count: int,
    sky_median: float,
    smooth_sky_broad: np.ndarray,
    grad_x_broad: np.ndarray,
    grad_y_broad: np.ndarray,
    horizon_y: np.ndarray,
    sat_labels: np.ndarray,
    sat_stats: np.ndarray,
    max_sat_blob_area: int,
    solar_elevation_deg: float | None = None,
    first_dot: tuple[int, int] | None = None,
    horizon_angle_deg: float | None = None,
    user_hfov_deg: float | None = None,
) -> dict:
    h, w = sky_bool.shape
    min_dim = min(h, w)
    max_dim = max(h, w)

    # Measure connected saturated disc size at (cx, cy) so HDR solar blooms scale radii cleanly
    lbl = int(sat_labels[cy, cx])
    blob_area = int(sat_stats[lbl, cv2.CC_STAT_AREA]) if lbl > 0 else 0
    r_blob = math.sqrt(blob_area / math.pi) if blob_area > 0 else 0.0

    r_core = max(6, int(min_dim * 0.015))
    r_mid = int(min(max_dim * 0.28, max(25.0, min_dim * 0.08, r_blob * 1.35)))
    r_far = int(min(max_dim * 0.44, max(60.0, min_dim * 0.18, r_blob * 2.15, r_mid * 1.55)))

    yy, xx = np.ogrid[:h, :w]
    dist_sq = (xx - cx) ** 2 + (yy - cy) ** 2

    core_zone = (dist_sq <= r_core ** 2) & sky_bool
    if not np.any(core_zone):
        core_zone = sky_bool

    core_lum_95 = float(np.percentile(luminance[core_zone], 95))
    core_sat_min = float(np.percentile(saturation[core_zone], 10))
    b_c, g_c, r_c = [int(c) for c in image_bgr[cy, cx]]

    lum_clip_score = float(np.clip((core_lum_95 - 232.0) / 23.0, 0.0, 1.0))
    sat_white_score = float(np.clip((75.0 - core_sat_min) / 60.0, 0.0, 1.0))
    score_core = 0.80 * lum_clip_score + 0.20 * sat_white_score
    if core_lum_95 >= 252.0 and core_sat_min <= 45.0:
        score_core = max(score_core, 0.96)

    contrast_delta = core_lum_95 - sky_median
    score_contrast = float(np.clip((contrast_delta - 35.0) / 85.0, 0.0, 1.0))

    r_halo_in = max(r_core * 1.5, r_blob * 0.95)
    r_halo_out = max(r_core * 4.5, min_dim * 0.07, r_blob * 1.65)
    halo_zone = (dist_sq >= r_halo_in ** 2) & (dist_sq <= r_halo_out ** 2) & sky_bool
    valid_halo = halo_zone & (luminance > sky_median * 0.8)
    if np.count_nonzero(valid_halo) >= 20:
        b_h = image_bgr[:, :, 0][valid_halo].astype(np.float32)
        r_h = image_bgr[:, :, 2][valid_halo].astype(np.float32)
        warmth_rb = float(np.mean(r_h - b_h))
        score_aureole = float(np.clip((warmth_rb + 5.0) / 30.0, 0.0, 1.0))
    else:
        warmth_rb = 0.0
        score_aureole = 0.4

    # Use bloom-matched Sobel gradients when the saturated disc exceeds broad blur scale
    if r_blob > min_dim * 0.05:
        sigma_bloom = min(max_dim * 0.14, max(8.0, r_blob * 0.45))
        mask_f = sky_bool.astype(np.float32)
        lum_f = luminance.astype(np.float32) * mask_f
        num_b = cv2.GaussianBlur(lum_f, (0, 0), sigmaX=sigma_bloom, sigmaY=sigma_bloom)
        den_b = cv2.GaussianBlur(mask_f, (0, 0), sigmaX=sigma_bloom, sigmaY=sigma_bloom)
        smooth_eval = np.where(sky_bool, num_b / np.maximum(den_b, 1e-4), -1.0)
        grad_x = cv2.Sobel(smooth_eval, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(smooth_eval, cv2.CV_32F, 0, 1, ksize=3)
    else:
        smooth_eval = smooth_sky_broad
        grad_x = grad_x_broad
        grad_y = grad_y_broad

    r_sym_min = int(max(8.0, min_dim * 0.02, r_blob * 0.70))
    r_sym_max = int(min(max_dim * 0.42, max(35.0, min_dim * 0.16, r_blob * 2.10)))
    sym_zone = (dist_sq >= r_sym_min ** 2) & (dist_sq <= r_sym_max ** 2) & sky_bool

    ys_s, xs_s = np.where(sym_zone)
    quadrant_scores = []
    observable_quads = 0
    if len(xs_s) >= 25:
        gx = grad_x[ys_s, xs_s]
        gy = grad_y[ys_s, xs_s]
        g_mag = np.hypot(gx, gy)

        ux = (cx - xs_s).astype(np.float32)
        uy = (cy - ys_s).astype(np.float32)
        u_mag = np.maximum(np.hypot(ux, uy), 1e-5)
        ux /= u_mag
        uy /= u_mag

        valid_g = g_mag > 1e-3
        if np.any(valid_g):
            cos_sim = (gx[valid_g] * ux[valid_g] + gy[valid_g] * uy[valid_g]) / g_mag[valid_g]
            w_g = g_mag[valid_g]
            radial_alignment = float(np.sum(cos_sim * w_g) / np.sum(w_g))

            dx_v = xs_s[valid_g] - cx
            dy_v = ys_s[valid_g] - cy
            quads = [
                (dx_v < 0) & (dy_v < 0),
                (dx_v >= 0) & (dy_v < 0),
                (dx_v < 0) & (dy_v >= 0),
                (dx_v >= 0) & (dy_v >= 0),
            ]
            for q_mask in quads:
                if np.count_nonzero(q_mask) >= 15:
                    observable_quads += 1
                    q_align = float(np.sum(cos_sim[q_mask] * w_g[q_mask]) / np.sum(w_g[q_mask]))
                    quadrant_scores.append(q_align)
                else:
                    quadrant_scores.append(0.0)
        else:
            radial_alignment = 0.0
    else:
        radial_alignment = 0.0

    converging_quads = sum(1 for q in quadrant_scores if q > 0.22)
    denom_quads = max(2, observable_quads)
    quadrant_factor = float(np.clip(converging_quads / float(denom_quads), 0.0, 1.0))

    if core_lum_95 >= 250.0 and radial_alignment >= 0.25 and converging_quads >= 2:
        quadrant_factor = max(quadrant_factor, 0.75)

    score_radial = float(np.clip((radial_alignment - 0.10) / 0.45, 0.0, 1.0)) * quadrant_factor

    mid_inner = max(r_core * 2, int(r_blob * 1.05))
    mid_ring = (dist_sq >= mid_inner ** 2) & (dist_sq <= r_mid ** 2) & sky_bool & (luminance > sky_median * 0.75)
    far_ring = (dist_sq > r_mid ** 2) & (dist_sq <= r_far ** 2) & sky_bool & (luminance > sky_median * 0.75)

    mid_lum = float(np.mean(luminance[mid_ring])) if np.any(mid_ring) else core_lum_95
    far_lum = float(np.mean(luminance[far_ring])) if np.any(far_ring) else sky_median
    radial_drop = max(0.0, core_lum_95 - mid_lum) + max(0.0, mid_lum - far_lum)
    score_falloff = float(np.clip(radial_drop / 75.0, 0.0, 1.0)) * quadrant_factor

    local_neighborhood = (dist_sq <= r_mid ** 2) & sky_bool
    local_clipped = int(np.count_nonzero((luminance >= 245) & local_neighborhood))
    global_clipped = int(np.count_nonzero((luminance >= 245) & sky_bool))
    local_clipped_pct = (local_clipped / float(sky_pixel_count)) * 100.0
    global_clipped_pct = (global_clipped / float(sky_pixel_count)) * 100.0

    if local_clipped == 0:
        score_compactness = 0.0
    elif global_clipped_pct <= 18.0:
        score_compactness = 1.0
    elif global_clipped_pct <= 35.0:
        score_compactness = float(np.clip(1.0 - (global_clipped_pct - 18.0) / 17.0, 0.25, 1.0))
    else:
        score_compactness = 0.15

    glow_thresh = max(sky_median + 20.0, core_lum_95 * 0.92)
    glow_mask = np.where((smooth_eval >= glow_thresh) & sky_bool, 255, 0).astype(np.uint8)
    g_ys, g_xs = np.where(glow_mask == 255)
    if len(g_xs) >= 10:
        bw = max(1, int(g_xs.max() - g_xs.min() + 1))
        bh = max(1, int(g_ys.max() - g_ys.min() + 1))
        aspect_ratio = max(bw / bh, bh / bw)
    else:
        aspect_ratio = 1.0
    shape_factor = float(np.clip(1.35 - 0.15 * aspect_ratio, 0.55, 1.0))
    if core_lum_95 >= 252.0 and local_clipped > 0:
        shape_factor = max(shape_factor, 0.85)

    top_margin_px = max(12, int(h * 0.035))
    edge_clipped_top = (cy < top_margin_px) and (core_lum_95 < 252.0)

    local_horizon_y = int(horizon_y[cx])
    above_horizon = cy <= (local_horizon_y + 10)

    linear_score = (
        0.32 * score_core
        + 0.20 * score_contrast
        + 0.22 * score_radial
        + 0.10 * score_falloff
        + 0.10 * score_compactness
        + 0.06 * score_aureole
    )

    lum_gate = float(np.clip((core_lum_95 - 215.0) / 33.0, 0.10, 1.0))
    raw_confidence = linear_score * (0.35 + 0.65 * lum_gate) * shape_factor

    # Penalize minor bright cloud patches when a dominant saturated solar bloom exists elsewhere
    if max_sat_blob_area > 0 and blob_area < max_sat_blob_area * 0.20 and max_sat_blob_area >= int(sky_pixel_count * 0.015):
        raw_confidence *= 0.55

    if edge_clipped_top:
        raw_confidence *= 0.40

    if not above_horizon:
        raw_confidence *= 0.20

    astro_geom_factor = _compute_astro_elevation_consistency(
        image_bgr.shape,
        cx,
        cy,
        horizon_y,
        solar_elevation_deg,
        first_dot=first_dot,
        horizon_angle_deg=horizon_angle_deg,
        user_hfov_deg=user_hfov_deg,
    )
    raw_confidence *= astro_geom_factor

    astro_note = f"{solar_elevation_deg:+.2f} deg" if solar_elevation_deg is not None else "Not provided"

    confidence = float(np.clip(raw_confidence, 0.0, 1.0))
    is_sun = confidence >= 0.55 and above_horizon and core_lum_95 >= 236.0

    if is_sun:
        if local_clipped > 0 and radial_alignment >= 0.28 and core_lum_95 >= 248:
            verdict = "SUN DETECTED (Direct / Clear Disk)"
        else:
            verdict = "SUN DETECTED (Diffused / Cloud-Veiled)"
    else:
        verdict = "NO SUN DETECTED (Cloud / Sky Glow)"

    return {
        "is_sun": is_sun,
        "verdict": verdict,
        "confidence": confidence,
        "center": (cx, cy),
        "x_pct": (cx / max(1, w - 1)) * 100.0,
        "y_pct": (cy / max(1, h - 1)) * 100.0,
        "rgb": (r_c, g_c, b_c),
        "core_lum": core_lum_95,
        "sky_median": sky_median,
        "contrast_delta": contrast_delta,
        "local_clipped_pct": local_clipped_pct,
        "radial_alignment": radial_alignment,
        "converging_quads": converging_quads,
        "radial_drop": radial_drop,
        "warmth_rb": warmth_rb,
        "aspect_ratio": aspect_ratio,
        "above_horizon": above_horizon,
        "astro_note": astro_note,
        "subscores": {
            "core_saturation": score_core,
            "contrast_spike": score_contrast,
            "radial_symmetry": score_radial,
            "radial_falloff": score_falloff,
            "compactness": score_compactness,
            "warm_aureole": score_aureole,
            "lum_gate": lum_gate,
            "shape_factor": shape_factor,
            "astro_geom": astro_geom_factor,
        },
        "radii": (r_core, r_mid, r_far),
        "smooth_sky_lum": smooth_eval,
    }


def detect_sun_in_sky(
    image_bgr: np.ndarray,
    sky_mask: np.ndarray,
    horizon_y: np.ndarray,
    solar_elevation_deg: float | None = None,
    first_dot: tuple[int, int] | None = None,
    horizon_angle_deg: float | None = None,
    user_hfov_deg: float | None = None,
):
    h, w = sky_mask.shape
    sky_bool = sky_mask == 255
    sky_pixel_count = int(np.count_nonzero(sky_bool))
    if sky_pixel_count < 50:
        raise ValueError("Insufficient sky area detected to evaluate sun presence.")

    luminance = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]

    mask_f = sky_bool.astype(np.float32)
    lum_f = luminance.astype(np.float32) * mask_f

    sigma_broad = max(8.0, min(h, w) * 0.035)
    num_broad = cv2.GaussianBlur(lum_f, (0, 0), sigmaX=sigma_broad, sigmaY=sigma_broad)
    den_broad = cv2.GaussianBlur(mask_f, (0, 0), sigmaX=sigma_broad, sigmaY=sigma_broad)
    smooth_sky_broad = np.where(sky_bool, num_broad / np.maximum(den_broad, 1e-4), -1.0)

    sigma_tight = max(3.0, min(h, w) * 0.009)
    num_tight = cv2.GaussianBlur(lum_f, (0, 0), sigmaX=sigma_tight, sigmaY=sigma_tight)
    den_tight = cv2.GaussianBlur(mask_f, (0, 0), sigmaX=sigma_tight, sigmaY=sigma_tight)
    smooth_sky_tight = np.where(sky_bool, num_tight / np.maximum(den_tight, 1e-4), -1.0)

    sky_lums = luminance[sky_bool]
    sky_median = float(np.median(sky_lums))

    grad_x = cv2.Sobel(smooth_sky_broad, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(smooth_sky_broad, cv2.CV_32F, 0, 1, ksize=3)

    sat_mask = np.where((luminance >= 248) & sky_bool, 255, 0).astype(np.uint8)
    num_sat, sat_labels, sat_stats, _ = cv2.connectedComponentsWithStats(sat_mask)
    max_sat_blob_area = int(np.max(sat_stats[1:, cv2.CC_STAT_AREA])) if num_sat > 1 else 0

    candidates = _generate_sun_candidates(luminance, sky_bool, smooth_sky_broad, smooth_sky_tight)
    evaluated = [
        _evaluate_sun_candidate(
            cx,
            cy,
            image_bgr,
            luminance,
            saturation,
            sky_bool,
            sky_pixel_count,
            sky_median,
            smooth_sky_broad,
            grad_x,
            grad_y,
            horizon_y,
            sat_labels=sat_labels,
            sat_stats=sat_stats,
            max_sat_blob_area=max_sat_blob_area,
            solar_elevation_deg=solar_elevation_deg,
            first_dot=first_dot,
            horizon_angle_deg=horizon_angle_deg,
            user_hfov_deg=user_hfov_deg,
        )
        for cx, cy in candidates
    ]

    best = max(evaluated, key=lambda item: item["confidence"])
    best["candidates"] = [item["center"] for item in sorted(evaluated, key=lambda x: x["confidence"], reverse=True)]
    return best


# ---------------------------------------------------------------------------
# 4. Unknown-Camera Focal Length / HFOV Self-Calibration & Compass Geometry
# ---------------------------------------------------------------------------

def solve_focal_length_from_sun_and_horizon(
    img_shape: tuple[int, ...],
    first_dot: tuple[int, int],
    horizon_angle_deg: float,
    sun_center: tuple[int, int],
    true_solar_elev_deg: float,
) -> tuple[float | None, float | None]:
    """
    Exact 3D pinhole self-calibration when camera specs (HFOV) are unknown.
    Uses the known astronomical solar elevation angle + detected horizon line:
        sin(alpha_sun) = (f * d_perp) / (sqrt(f^2 + h_up^2) * sqrt(u_s^2 + v_s_up^2 + f^2))
    Returns (f_px, hfov_deg) or (None, None) if geometry is degenerate (e.g. Sun right on horizon).
    """
    if true_solar_elev_deg < 4.0 or true_solar_elev_deg > 85.0:
        return None, None

    h, w = img_shape[:2]
    cx0, cy0 = w / 2.0, h / 2.0
    roll_rad = math.radians(horizon_angle_deg)
    cos_r, sin_r = math.cos(roll_rad), math.sin(roll_rad)

    dx_s = sun_center[0] - cx0
    dy_s = sun_center[1] - cy0
    u_s = dx_s * cos_r + dy_s * sin_r
    v_s_up = dx_s * sin_r - dy_s * cos_r

    dx_h = first_dot[0] - cx0
    dy_h = first_dot[1] - cy0
    h_up = dx_h * sin_r - dy_h * cos_r

    d_perp = v_s_up - h_up
    if d_perp <= 4.0:
        return None, None

    target_sin = math.sin(math.radians(true_solar_elev_deg))
    if target_sin <= 0.05:
        return None, None

    def predicted_sin_elev(f: float) -> float:
        denom = math.sqrt(f * f + h_up * h_up) * math.sqrt(u_s * u_s + v_s_up * v_s_up + f * f)
        return (f * d_perp) / max(denom, 1e-9)

    f_min = (w / 2.0) / math.tan(math.radians(165.0 / 2.0))
    f_max = (w / 2.0) / math.tan(math.radians(15.0 / 2.0))

    grid = np.geomspace(f_min, f_max, 80)
    vals = [predicted_sin_elev(float(fg)) - target_sin for fg in grid]

    best_idx = int(np.argmin(np.abs(vals)))
    lo = float(grid[max(0, best_idx - 1)])
    hi = float(grid[min(len(grid) - 1, best_idx + 1)])

    for _ in range(45):
        mid = 0.5 * (lo + hi)
        if predicted_sin_elev(mid) > target_sin:
            if predicted_sin_elev(hi) < predicted_sin_elev(lo):
                lo = mid
            else:
                hi = mid
        else:
            if predicted_sin_elev(hi) < predicted_sin_elev(lo):
                hi = mid
            else:
                lo = mid

    f_est = 0.5 * (lo + hi)
    if abs(predicted_sin_elev(f_est) - target_sin) > 0.03:
        return None, None

    hfov_est = math.degrees(2.0 * math.atan((w / 2.0) / f_est))
    return float(f_est), float(hfov_est)


def compute_frame_center_pointing(
    img_shape: tuple[int, ...],
    first_dot: tuple[int, int],
    horizon_angle_deg: float,
    sun_res: dict,
    hfov_deg: float = 78.0,
    hfov_source: str = "default",
    solar_azimuth_deg: float | None = None,
    solar_elevation_deg: float | None = None,
    force_bearing: bool = False,
):
    h, w = img_shape[:2]
    center_px = (w // 2, h // 2)
    cx0, cy0 = w / 2.0, h / 2.0
    sun_cx, sun_cy = sun_res["center"]

    hfov_clamped = float(np.clip(hfov_deg, 10.0, 175.0))
    f_px = (w / 2.0) / math.tan(math.radians(hfov_clamped / 2.0))

    roll_rad = math.radians(horizon_angle_deg)
    cos_r, sin_r = math.cos(roll_rad), math.sin(roll_rad)

    dx_h = first_dot[0] - cx0
    dy_h = first_dot[1] - cy0
    h_up = dx_h * sin_r - dy_h * cos_r

    dx_s = sun_cx - cx0
    dy_s = sun_cy - cy0
    u_s = dx_s * cos_r + dy_s * sin_r
    v_s_up = dx_s * sin_r - dy_s * cos_r

    center_pitch_deg = -math.degrees(math.atan2(h_up, f_px))

    z_w_sun = (f_px * f_px + v_s_up * h_up) / math.sqrt(f_px * f_px + h_up * h_up)
    sun_rel_az_deg = math.degrees(math.atan2(u_s, max(z_w_sun, 1e-5)))

    d_sun_above_horiz = v_s_up - h_up
    y_w_sun = (f_px * d_sun_above_horiz) / math.sqrt(f_px * f_px + h_up * h_up)
    r_norm = math.sqrt(u_s * u_s + v_s_up * v_s_up + f_px * f_px)
    visual_sun_elev_deg = math.degrees(math.asin(max(-1.0, min(1.0, y_w_sun / max(r_norm, 1e-5)))))

    center_rel_sun_deg = -sun_rel_az_deg
    if abs(center_rel_sun_deg) < 0.15:
        rel_dir_text = "DIRECTLY AT Sun (0.0 deg)"
    elif center_rel_sun_deg < 0:
        rel_dir_text = f"{abs(center_rel_sun_deg):.2f} deg LEFT of Sun"
    else:
        rel_dir_text = f"{abs(center_rel_sun_deg):.2f} deg RIGHT of Sun"

    can_resolve_compass = (sun_res["is_sun"] or force_bearing) and (solar_azimuth_deg is not None)

    if can_resolve_compass:
        center_azimuth_deg = (solar_azimuth_deg + center_rel_sun_deg) % 360.0
        compass_abbr, compass_full = azimuth_to_compass(center_azimuth_deg)
        sun_abbr, sun_full = azimuth_to_compass(solar_azimuth_deg)
        status = "CONFIRMED" if sun_res["is_sun"] else "ESTIMATED (--force-sun-bearing)"
    else:
        center_azimuth_deg = None
        compass_abbr, compass_full = "N/A", "Unknown"
        if solar_azimuth_deg is not None:
            sun_abbr, sun_full = azimuth_to_compass(solar_azimuth_deg)
            status = "UNAVAILABLE (Sun not confirmed in frame; use --force-sun-bearing to override)"
        else:
            sun_abbr, sun_full = "N/A", "Unknown"
            status = "RELATIVE ONLY (provide --lat --lon --utc or --sun-azimuth for compass side)"

    return {
        "status": status,
        "frame_center_px": center_px,
        "f_px": f_px,
        "hfov_deg": hfov_clamped,
        "hfov_source": hfov_source,
        "horizon_roll_deg": horizon_angle_deg,
        "center_pitch_deg": center_pitch_deg,
        "visual_sun_elev_deg": visual_sun_elev_deg,
        "sun_rel_az_deg": sun_rel_az_deg,
        "center_rel_sun_deg": center_rel_sun_deg,
        "rel_dir_text": rel_dir_text,
        "solar_azimuth_deg": solar_azimuth_deg,
        "solar_elevation_deg": solar_elevation_deg,
        "sun_compass_abbr": sun_abbr,
        "sun_compass_full": sun_full,
        "center_azimuth_deg": center_azimuth_deg,
        "compass_abbr": compass_abbr,
        "compass_full": compass_full,
    }


# ---------------------------------------------------------------------------
# 5. Visualization Rendering
# ---------------------------------------------------------------------------

def render_detection_images(
    image_bgr: np.ndarray,
    sky_mask: np.ndarray,
    horizon_y: np.ndarray,
    first_dot: tuple[int, int],
    last_dot: tuple[int, int],
    res: dict,
    pointing: dict,
    extra_banner: str | None = None,
):
    h, w = image_bgr.shape[:2]
    cx, cy = res["center"]
    fcx, fcy = pointing["frame_center_px"]
    is_sun = res["is_sun"]

    ring_color = (0, 225, 255) if is_sun else (110, 110, 235)
    badge_color = (40, 210, 90) if is_sun else (70, 70, 235)

    preview = image_bgr.copy()

    pts = np.column_stack((np.arange(w, dtype=np.int32), horizon_y)).reshape((-1, 1, 2))
    cv2.polylines(preview, [pts], isClosed=False, color=(0, 220, 0), thickness=2, lineType=cv2.LINE_AA)
    cv2.line(preview, first_dot, last_dot, (0, 255, 255), 2, lineType=cv2.LINE_AA)

    r_core, r_mid, r_far = res["radii"]
    for idx, rad in enumerate((r_core, r_mid, r_far)):
        thick = 2 if idx == 0 else 1
        cv2.circle(preview, (cx, cy), rad, (0, 0, 0), thick + 2, lineType=cv2.LINE_AA)
        cv2.circle(preview, (cx, cy), rad, ring_color, thick, lineType=cv2.LINE_AA)

    tick = r_core + 10
    cv2.line(preview, (cx - tick, cy), (cx + tick, cy), (0, 0, 0), 3, lineType=cv2.LINE_AA)
    cv2.line(preview, (cx, cy - tick), (cx, cy + tick), (0, 0, 0), 3, lineType=cv2.LINE_AA)
    cv2.line(preview, (cx - tick, cy), (cx + tick, cy), (255, 255, 255), 1, lineType=cv2.LINE_AA)
    cv2.line(preview, (cx, cy - tick), (cx, cy + tick), (255, 255, 255), 1, lineType=cv2.LINE_AA)

    if is_sun:
        cv2.line(preview, (fcx, fcy), (cx, cy), (0, 0, 0), 3, lineType=cv2.LINE_AA)
        cv2.line(preview, (fcx, fcy), (cx, cy), (255, 210, 60), 1, lineType=cv2.LINE_AA)

    c_rad = max(12, int(min(h, w) * 0.02))
    cv2.circle(preview, (fcx, fcy), c_rad, (0, 0, 0), 4, lineType=cv2.LINE_AA)
    cv2.circle(preview, (fcx, fcy), c_rad, (255, 220, 50), 2, lineType=cv2.LINE_AA)
    cv2.line(preview, (fcx - c_rad - 8, fcy), (fcx + c_rad + 8, fcy), (255, 220, 50), 2, lineType=cv2.LINE_AA)
    cv2.line(preview, (fcx, fcy - c_rad - 8), (fcx, fcy + c_rad + 8), (255, 220, 50), 2, lineType=cv2.LINE_AA)

    if pointing["center_azimuth_deg"] is not None:
        center_tag = f"CENTER: {pointing['center_azimuth_deg']:.1f} deg {pointing['compass_abbr']} ({pointing['compass_full']})"
    else:
        center_tag = f"CENTER: {pointing['rel_dir_text']}"

    font = cv2.FONT_HERSHEY_SIMPLEX
    tag_scale = max(0.48, min(0.95, w / 1800.0))
    tag_thick = 1 if tag_scale < 0.7 else 2
    cv2.putText(preview, center_tag, (fcx + c_rad + 10, fcy + 5), font, tag_scale, (0, 0, 0), tag_thick + 2, cv2.LINE_AA)
    cv2.putText(preview, center_tag, (fcx + c_rad + 10, fcy + 5), font, tag_scale, (255, 230, 80), tag_thick, cv2.LINE_AA)

    if pointing["center_azimuth_deg"] is not None:
        bearing_line = (
            f"Frame Center Pointing: {pointing['center_azimuth_deg']:.2f} deg "
            f"[{pointing['compass_abbr']} - {pointing['compass_full']}]"
        )
        if pointing["solar_azimuth_deg"] is not None:
            sun_az_line = (
                f"Sun Azimuth: {pointing['solar_azimuth_deg']:.2f} deg ({pointing['sun_compass_abbr']}) | "
                f"HFOV: {pointing['hfov_deg']:.1f} deg ({pointing['hfov_source']})"
            )
        else:
            sun_az_line = f"HFOV: {pointing['hfov_deg']:.1f} deg ({pointing['hfov_source']})"
    else:
        bearing_line = f"Frame Center Pointing: {pointing['status']}"
        sun_az_line = (
            f"Center vs Peak Sky: {pointing['rel_dir_text']} | "
            f"HFOV: {pointing['hfov_deg']:.1f} deg ({pointing['hfov_source']})"
        )

    lines = [
        f"{res['verdict']} (Conf: {res['confidence'] * 100.0:.1f}%)",
        bearing_line,
        sun_az_line,
        f"Camera Pitch: {pointing['center_pitch_deg']:+.2f} deg | Horizon Roll: {pointing['horizon_roll_deg']:+.2f} deg",
        f"Core Lum: {res['core_lum']:.0f}/255 | Sky Median: {res['sky_median']:.0f} (+{res['contrast_delta']:.0f}) | Quads: {res['converging_quads']}/4",
        f"Radial Align: {res['radial_alignment']:+.2f} | Clipped: {res['local_clipped_pct']:.2f}% | Solar Elev: {res['astro_note']}",
    ]
    if extra_banner:
        lines.append(extra_banner)

    font_scale = max(0.46, min(1.20, w / 2250.0))
    thickness = 1 if font_scale < 0.72 else 2
    pad = max(12, int(16 * font_scale))
    gap = max(7, int(10 * font_scale))

    sizes = [cv2.getTextSize(line, font, font_scale, thickness)[0] for line in lines]
    box_w = max(s[0] for s in sizes) + pad * 2
    line_h = max(s[1] for s in sizes)
    box_h = len(lines) * line_h + (len(lines) - 1) * gap + pad * 2

    box_x = 20
    box_y = 20
    if cx < box_x + box_w + 40 and cy < box_y + box_h + 40:
        box_x = max(20, w - box_w - 20)

    card = preview.copy()
    cv2.rectangle(card, (box_x, box_y), (box_x + box_w, box_y + box_h), (16, 18, 22), -1)
    preview = cv2.addWeighted(preview, 0.22, card, 0.78, 0)
    cv2.rectangle(preview, (box_x, box_y), (box_x + box_w, box_y + box_h), badge_color, 2, lineType=cv2.LINE_AA)

    curr_y = box_y + pad + line_h
    for i, line in enumerate(lines):
        if i == 0:
            color = badge_color
        elif i == 1:
            color = (255, 230, 80)
        else:
            color = (242, 242, 242)
        cv2.putText(preview, line, (box_x + pad, curr_y), font, font_scale, color, thickness, cv2.LINE_AA)
        curr_y += line_h + gap

    smooth_lum = res["smooth_sky_lum"]
    sky_bool = sky_mask == 255
    if np.any(sky_bool):
        s_min = float(smooth_lum[sky_bool].min())
        s_max = float(smooth_lum[sky_bool].max())
        norm = np.clip((smooth_lum - s_min) / max(1e-4, s_max - s_min) * 255.0, 0, 255).astype(np.uint8)
    else:
        norm = np.zeros((h, w), dtype=np.uint8)

    diag_map = cv2.applyColorMap(norm, cv2.COLORMAP_VIRIDIS)
    diag_map[~sky_bool] = (15, 15, 18)
    for rad in (r_core, r_mid, r_far):
        cv2.circle(diag_map, (cx, cy), rad, ring_color, 2, lineType=cv2.LINE_AA)
    cv2.circle(diag_map, (fcx, fcy), c_rad, (255, 220, 50), 2, lineType=cv2.LINE_AA)

    return preview, diag_map


# ---------------------------------------------------------------------------
# 6. Drone Video Compass Tracking & Automatic Camera Calibration
# ---------------------------------------------------------------------------

def estimate_yaw_delta_deg(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    prev_sky_mask: np.ndarray,
    horizon_angle_deg: float,
    f_px: float,
) -> float:
    """
    Estimates horizontal camera yaw change (degrees, + = turned right / clockwise)
    between two frames using Lucas-Kanade optical flow near the horizon band.
    """
    h, w = prev_gray.shape[:2]

    dilated_sky = cv2.dilate(prev_sky_mask, np.ones((45, 45), np.uint8))
    dilated_ground = cv2.dilate(cv2.bitwise_not(prev_sky_mask), np.ones((45, 45), np.uint8))
    horizon_band = cv2.bitwise_and(dilated_sky, dilated_ground)

    margin_x = max(10, int(w * 0.03))
    margin_y = max(10, int(h * 0.03))
    roi = np.zeros_like(prev_gray)
    roi[margin_y : h - margin_y, margin_x : w - margin_x] = 255
    band_roi = cv2.bitwise_and(horizon_band, roi)
    if np.count_nonzero(band_roi) < 500:
        band_roi = roi

    pts0 = cv2.goodFeaturesToTrack(prev_gray, maxCorners=250, qualityLevel=0.01, minDistance=12, mask=band_roi)
    if pts0 is None or len(pts0) < 8:
        pts0 = cv2.goodFeaturesToTrack(prev_gray, maxCorners=250, qualityLevel=0.01, minDistance=12, mask=roi)
    if pts0 is None or len(pts0) < 6:
        return 0.0

    pts1, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, curr_gray, pts0, None, winSize=(21, 21), maxLevel=3
    )
    if pts1 is None or status is None:
        return 0.0

    good = status.ravel() == 1
    if np.count_nonzero(good) < 6:
        return 0.0

    flow = pts1[good] - pts0[good]
    dx = flow[:, 0, 0]
    dy = flow[:, 0, 1]

    roll_rad = math.radians(horizon_angle_deg)
    du = dx * math.cos(roll_rad) + dy * math.sin(roll_rad)
    median_du = float(np.median(du))

    return -math.degrees(math.atan2(median_du, f_px))


def circular_mean_deg(angles_deg: list[float]) -> float:
    rads = [math.radians(a) for a in angles_deg]
    sin_sum = sum(math.sin(r) for r in rads)
    cos_sum = sum(math.cos(r) for r in rads)
    return math.degrees(math.atan2(sin_sum, cos_sum)) % 360.0


def process_video_pipeline(
    video_path: str,
    session: ort.InferenceSession,
    args,
    start_dt_utc: datetime | None,
):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"OpenCV could not open video '{video_path}'.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or math.isnan(fps):
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    step = 1 if args.sample_fps <= 0 else max(1, int(round(fps / args.sample_fps)))
    out_fps = fps / step

    print(
        f"Processing drone video: {video_path} ({width}x{height} @ {fps:.2f} fps, "
        f"{total_frames} frames, sampling every {step} frame(s) -> {out_fps:.2f} fps)"
    )

    records = []
    f_px_candidates = []

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % step != 0:
            frame_idx += 1
            continue

        time_sec = frame_idx / fps
        frame_dt = (start_dt_utc + timedelta(seconds=time_sec)) if start_dt_utc is not None else None

        solar_elev = None
        solar_az = args.sun_azimuth
        if frame_dt is not None and args.lat is not None and args.lon is not None:
            calc_elev, calc_az = compute_solar_position_deg(args.lat, args.lon, frame_dt)
            solar_elev = calc_elev
            if solar_az is None:
                solar_az = calc_az

        sky_mask, _ = get_sky_ground_masks(frame, session)
        try:
            first_dot, last_dot, roll_deg, horizon_y = find_horizon_endpoints_and_angle(sky_mask)
            horizon_ok = True
        except ValueError:
            first_dot = (0, height // 2)
            last_dot = (width - 1, height // 2)
            roll_deg = 0.0
            horizon_y = np.full(width, height // 2, dtype=np.int32)
            horizon_ok = False

        sun_res = detect_sun_in_sky(
            frame,
            sky_mask,
            horizon_y,
            solar_elevation_deg=solar_elev,
            first_dot=first_dot if horizon_ok else None,
            horizon_angle_deg=roll_deg if horizon_ok else None,
            user_hfov_deg=args.hfov,
        )

        if args.hfov is None and horizon_ok and sun_res["is_sun"] and solar_elev is not None:
            f_est, hfov_est = solve_focal_length_from_sun_and_horizon(
                frame.shape, first_dot, roll_deg, sun_res["center"], solar_elev
            )
            if f_est is not None and hfov_est is not None and 20.0 <= hfov_est <= 165.0:
                f_px_candidates.append(f_est)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        records.append(
            {
                "frame_idx": frame_idx,
                "time_sec": time_sec,
                "utc_iso": frame_dt.isoformat() if frame_dt is not None else "",
                "frame": frame,
                "gray": gray,
                "sky_mask": sky_mask,
                "horizon_y": horizon_y,
                "first_dot": first_dot,
                "last_dot": last_dot,
                "roll_deg": roll_deg,
                "horizon_ok": horizon_ok,
                "sun_res": sun_res,
                "solar_elev": solar_elev,
                "solar_az": solar_az,
            }
        )
        frame_idx += 1

    cap.release()
    if not records:
        raise ValueError("No readable frames extracted from the video.")

    if args.hfov is not None:
        final_hfov = float(np.clip(args.hfov, 10.0, 175.0))
        hfov_source = "user-provided"
    elif len(f_px_candidates) >= 1:
        median_f = float(np.median(f_px_candidates))
        final_hfov = math.degrees(2.0 * math.atan((width / 2.0) / median_f))
        hfov_source = f"auto-calibrated ({len(f_px_candidates)} sun frames)"
    else:
        final_hfov = 78.0
        hfov_source = "default fallback (no sun frames for auto-cal)"

    calibrated_f_px = (width / 2.0) / math.tan(math.radians(final_hfov / 2.0))

    yaw_deltas = [0.0] * len(records)
    for i in range(1, len(records)):
        yaw_deltas[i] = estimate_yaw_delta_deg(
            records[i - 1]["gray"],
            records[i]["gray"],
            records[i - 1]["sky_mask"],
            records[i]["roll_deg"],
            calibrated_f_px,
        )

    direct_az = [None] * len(records)
    pointings = []
    for i, rec in enumerate(records):
        pt = compute_frame_center_pointing(
            rec["frame"].shape,
            rec["first_dot"],
            rec["roll_deg"],
            rec["sun_res"],
            hfov_deg=final_hfov,
            hfov_source=hfov_source,
            solar_azimuth_deg=rec["solar_az"],
            solar_elevation_deg=rec["solar_elev"],
            force_bearing=args.force_sun_bearing,
        )
        pointings.append(pt)
        if pt["center_azimuth_deg"] is not None:
            direct_az[i] = pt["center_azimuth_deg"]

    resolved_az = list(direct_az)
    tracking_modes = ["SUN-LOCKED" if az is not None else "UNRESOLVED" for az in direct_az]

    for i in range(1, len(records)):
        if resolved_az[i] is None and resolved_az[i - 1] is not None:
            resolved_az[i] = (resolved_az[i - 1] + yaw_deltas[i]) % 360.0
            tracking_modes[i] = "GYRO-FLOW (fwd)"

    for i in range(len(records) - 2, -1, -1):
        if resolved_az[i] is None and resolved_az[i + 1] is not None:
            resolved_az[i] = (resolved_az[i + 1] - yaw_deltas[i + 1]) % 360.0
            tracking_modes[i] = "GYRO-FLOW (back)"

    for i, pt in enumerate(pointings):
        if resolved_az[i] is not None:
            az = resolved_az[i]
            abbr, full = azimuth_to_compass(az)
            pt["center_azimuth_deg"] = az
            pt["compass_abbr"] = abbr
            pt["compass_full"] = full
            pt["status"] = tracking_modes[i]

    os.makedirs(VIDEO_OUT_PATH, exist_ok=True)
    out_video_path = os.path.join(VIDEO_OUT_PATH, "compass_annotated.mp4")
    out_csv_path = os.path.join(VIDEO_OUT_PATH, "video_compass_log.csv")
    out_summary_path = os.path.join(VIDEO_OUT_PATH, "video_summary_report.txt")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_video_path, fourcc, out_fps, (width, height))

    with open(out_csv_path, "w", newline="", encoding="utf-8") as csv_f:
        csv_writer = csv.writer(csv_f)
        csv_writer.writerow(
            [
                "frame_idx",
                "time_sec",
                "utc_iso",
                "sun_detected",
                "sun_confidence",
                "tracking_mode",
                "center_azimuth_deg",
                "compass_abbr",
                "compass_full",
                "camera_pitch_deg",
                "horizon_roll_deg",
                "calibrated_hfov_deg",
                "solar_azimuth_deg",
                "solar_elevation_deg",
            ]
        )

        for i, rec in enumerate(records):
            pt = pointings[i]
            sr = rec["sun_res"]
            banner = f"Video t={rec['time_sec']:.2f}s | Mode: {tracking_modes[i]}"
            vis_frame, _ = render_detection_images(
                rec["frame"],
                rec["sky_mask"],
                rec["horizon_y"],
                rec["first_dot"],
                rec["last_dot"],
                sr,
                pt,
                extra_banner=banner,
            )
            writer.write(vis_frame)

            csv_writer.writerow(
                [
                    rec["frame_idx"],
                    f"{rec['time_sec']:.3f}",
                    rec["utc_iso"],
                    "YES" if sr["is_sun"] else "NO",
                    f"{sr['confidence']:.4f}",
                    tracking_modes[i],
                    f"{pt['center_azimuth_deg']:.2f}" if pt["center_azimuth_deg"] is not None else "",
                    pt["compass_abbr"],
                    pt["compass_full"],
                    f"{pt['center_pitch_deg']:.2f}",
                    f"{pt['horizon_roll_deg']:.2f}",
                    f"{final_hfov:.2f}",
                    f"{rec['solar_az']:.2f}" if rec["solar_az"] is not None else "",
                    f"{rec['solar_elev']:.2f}" if rec["solar_elev"] is not None else "",
                ]
            )

    writer.release()

    best_i = int(np.argmax([r["sun_res"]["confidence"] for r in records]))
    best_rec = records[best_i]
    best_pt = pointings[best_i]

    sun_locked_count = sum(1 for m in tracking_modes if m == "SUN-LOCKED")
    valid_bearings = [az for az in resolved_az if az is not None]
    if valid_bearings:
        mean_az = circular_mean_deg(valid_bearings)
        mean_abbr, mean_full = azimuth_to_compass(mean_az)
        bearing_summary = (
            f"Mean Flight Heading: {mean_az:.2f} deg ({mean_abbr} - {mean_full}) | "
            f"Start: {valid_bearings[0]:.2f} deg -> End: {valid_bearings[-1]:.2f} deg"
        )
    else:
        bearing_summary = "Mean Flight Heading: UNAVAILABLE (no Sun detected in clip and no --sun-azimuth provided)"

    video_report = (
        f"Video: {video_path}\n"
        f"Resolution: {width}x{height} | Native FPS: {fps:.2f} | Sampled Frames: {len(records)}\n"
        f"Calibrated Camera HFOV: {final_hfov:.2f} deg (f={calibrated_f_px:.1f} px, source: {hfov_source})\n"
        f"Direct Sun-Locked Frames: {sun_locked_count}/{len(records)} ({(sun_locked_count / len(records)) * 100.0:.1f}%)\n"
        f"{bearing_summary}\n"
        f"Best Keyframe: frame #{best_rec['frame_idx']} (t={best_rec['time_sec']:.2f}s, "
        f"Sun conf={best_rec['sun_res']['confidence'] * 100.0:.1f}%)\n"
    )
    with open(out_summary_path, "w", encoding="utf-8") as f:
        f.write(video_report)

    print(video_report.strip())
    return best_rec, best_pt, final_hfov, hfov_source


# ---------------------------------------------------------------------------
# 7. CLI & Unified Entrypoint
# ---------------------------------------------------------------------------

def resolve_input_path(cli_path: str | None) -> str:
    if cli_path:
        return cli_path
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.mp4", "*.avi", "*.mov", "*.mkv"):
        matches = [f for f in glob.glob(ext) if not f.startswith(("sky_", "ground_", "horizon_", "warm_", "sun_"))]
        if matches:
            return matches[0]
    raise FileNotFoundError("No image or video found. Run: python horizon_sun_compass.py path/to/file")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Unified Horizon Segmentation, Optional Noise Test (--no-noise), Sky Warm Map (--no-warm-map), "
            "Sun Detector, Unknown-Camera HFOV Auto-Calibration, and Frame Center Compass Bearing."
        )
    )
    parser.add_argument("input_path", nargs="?", default=None, help="Path to an image or drone video file.")

    parser.add_argument(
        "--no-noise",
        action="store_true",
        help="Skip synthetic noise and denoising stages; process only the original image/keyframe.",
    )
    parser.add_argument(
        "--no-warm-map",
        action="store_true",
        help="Skip generating and saving sky warm-map diagnostic images and report.",
    )
    parser.add_argument(
        "--noise",
        type=float,
        default=35.0,
        help="Gaussian noise standard deviation (0-255 scale) when --no-noise is not set. Default: 35.0",
    )
    parser.add_argument(
        "--denoise",
        choices=["nlm", "bilateral", "median", "gaussian", "none"],
        default="nlm",
        help="Denoising algorithm applied to noisy test image. Default: nlm",
    )
    parser.add_argument(
        "--denoise-strength",
        type=float,
        default=None,
        help="Denoising filter strength (defaults to min(20.0, 0.25 * --noise)).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible noise generation. Default: 42",
    )

    parser.add_argument(
        "--hfov",
        type=float,
        default=None,
        help="Camera horizontal FOV in degrees. Omit to auto-calibrate from Sun elevation + horizon!",
    )
    parser.add_argument("--lat", type=float, default=None, help="Camera latitude in degrees (e.g. 49.84).")
    parser.add_argument("--lon", type=float, default=None, help="Camera longitude in degrees (e.g. 24.03).")
    parser.add_argument(
        "--utc",
        type=str,
        default=None,
        help="UTC timestamp (or video start UTC) in ISO format (e.g. 2026-11-14T11:30:00Z).",
    )
    parser.add_argument(
        "--sun-azimuth",
        type=float,
        default=None,
        help="Optional direct solar azimuth in degrees (0=N, 90=E, 180=S, 270=W) overriding GPS/UTC.",
    )
    parser.add_argument(
        "--force-sun-bearing",
        action="store_true",
        help="Compute compass bearing from brightest sky peak even if Sun confidence is below threshold.",
    )
    parser.add_argument(
        "--sample-fps",
        type=float,
        default=5.0,
        help="Sampling rate in FPS for video inputs (0 = process every native frame). Default: 5.0",
    )

    parser.add_argument(
        "--colormap",
        choices=list(COLORMAPS.keys()),
        default="viridis",
        help="Base heatmap color scale for original_sky_only. Default: viridis",
    )
    parser.add_argument(
        "--hot-color",
        choices=list(HOT_OUTLINE_COLORS.keys()),
        default="red",
        help="Contrasting color used to outline and tint the hottest sky zone. Default: red",
    )
    parser.add_argument(
        "--hot-fill",
        type=float,
        default=0.25,
        help="Translucent tint opacity inside the hottest sky zone (0.0 = outline only). Default: 0.25",
    )
    parser.add_argument(
        "--hot-top-pct",
        type=float,
        default=5.0,
        help="Top sky luminance percentage included in the outlined hottest cluster. Default: 5.0",
    )
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="Use raw 0-255 luminance instead of stretching sky brightness to full scale.",
    )
    parser.add_argument(
        "--blend",
        type=float,
        default=0.55,
        help="Heatmap opacity (0.0 to 1.0) for warm_map_overlay.jpg. Default: 0.55",
    )
    parser.add_argument(
        "--hide-details",
        action="store_true",
        help="Disable the outline, reticle, and info callout card on the warm map.",
    )
    return parser.parse_args()


def save_still_deliverables(
    img: np.ndarray,
    source_label: str,
    session: ort.InferenceSession,
    args,
    solar_elev: float | None,
    solar_az: float | None,
    override_hfov: float | None = None,
    override_hfov_source: str | None = None,
):
    orig_first, orig_last, orig_angle, orig_sky_mask, orig_sky_only, orig_horizon_y = (
        process_and_save_horizon(img, "original", session, OUT_PATH)
    )

    summary_lines = [
        f"Source: {source_label}",
        f"1. Original -> First: {orig_first} | Last: {orig_last} | Angle: {orig_angle:.4f} deg",
    ]

    if args.no_noise:
        summary_lines.append("Noise/Denoise Benchmark: SKIPPED (--no-noise)")
    else:
        noisy_img = add_gaussian_noise(img, sigma=args.noise, seed=args.seed)
        cv2.imwrite(os.path.join(OUT_PATH, "noisy_input.jpg"), noisy_img)
        try:
            noisy_first, noisy_last, noisy_angle, _, _, _ = process_and_save_horizon(
                noisy_img, "noisy", session, OUT_PATH, subtitle=f"sigma={args.noise:g}"
            )
            noisy_drift = abs(noisy_angle - orig_angle)
            summary_lines.append(
                f"2. Noisy    -> First: {noisy_first} | Last: {noisy_last} | "
                f"Angle: {noisy_angle:.4f} deg (drift: {noisy_drift:.4f} deg)"
            )
        except ValueError as e:
            summary_lines.append(f"2. Noisy    -> FAILED ({e})")

        strength = (
            args.denoise_strength
            if args.denoise_strength is not None
            else min(20.0, max(5.0, args.noise * 0.25))
        )
        cleaned_img = clean_noisy_image(noisy_img, method=args.denoise, strength=strength)
        cv2.imwrite(os.path.join(OUT_PATH, "denoised_input.jpg"), cleaned_img)
        try:
            clean_first, clean_last, clean_angle, _, _, _ = process_and_save_horizon(
                cleaned_img,
                "denoised",
                session,
                OUT_PATH,
                subtitle=f"{args.denoise}, h={strength:g}",
            )
            clean_drift = abs(clean_angle - orig_angle)
            summary_lines.append(
                f"3. Denoised -> First: {clean_first} | Last: {clean_last} | "
                f"Angle: {clean_angle:.4f} deg (drift: {clean_drift:.4f} deg)"
            )
        except ValueError as e:
            summary_lines.append(f"3. Denoised -> FAILED ({e})")

    horizon_summary = "\n".join(summary_lines) + "\n"
    with open(os.path.join(OUT_PATH, "angle_comparison.txt"), "w", encoding="utf-8") as f:
        f.write(horizon_summary)

    print(horizon_summary.strip())

    sun_res = detect_sun_in_sky(
        img,
        orig_sky_mask,
        orig_horizon_y,
        solar_elevation_deg=solar_elev,
        first_dot=orig_first,
        horizon_angle_deg=orig_angle,
        user_hfov_deg=override_hfov if override_hfov is not None else args.hfov,
    )

    if args.no_warm_map:
        print("-" * 60)
        print("Sky Warm Map: SKIPPED (--no-warm-map)")
    else:
        warm_full, warm_overlay, spot = create_multi_color_warm_map(
            orig_sky_only,
            colormap_name=args.colormap,
            normalize=not args.no_normalize,
            blend_alpha=float(np.clip(args.blend, 0.0, 1.0)),
            show_details=not args.hide_details,
            hot_color_name=args.hot_color,
            hot_fill_alpha=float(np.clip(args.hot_fill, 0.0, 1.0)),
            hot_top_pct=max(0.5, args.hot_top_pct),
            valid_mask=orig_sky_mask,
            extra_candidates=sun_res.get("candidates"),
        )

        warm_full_path = os.path.join(WARM_OUT_PATH, "warm_map_full.jpg")
        warm_overlay_path = os.path.join(WARM_OUT_PATH, "warm_map_overlay.jpg")
        warm_report_path = os.path.join(WARM_OUT_PATH, "warm_map_report.txt")

        cv2.imwrite(warm_full_path, warm_full)
        cv2.imwrite(warm_overlay_path, warm_overlay)

        w_cx, w_cy = spot["center"]
        wr, wg, wb = spot["rgb"]
        warm_report = (
            f"Source: original_sky_only ({source_label})\n"
            f"Colormap: {args.colormap} | Hotspot Outline: {args.hot_color}\n"
            f"Hottest Sky Spot Center: ({w_cx}, {w_cy}) [{spot['x_pct']:.1f}% from left, {spot['y_pct']:.1f}% from top]\n"
            f"Peak Sky Luminance: {spot['peak_lum']}/255 ({spot['bright_pct']:.1f}%)\n"
            f"Hotspot Cluster Area: {spot['area_px']} px ({spot['area_pct']:.2f}% {spot['area_label']})\n"
            f"Original Color at Peak (RGB): ({wr}, {wg}, {wb})\n"
        )
        with open(warm_report_path, "w", encoding="utf-8") as f:
            f.write(warm_report)

        print("-" * 60)
        print(warm_report.strip())

    if override_hfov is not None:
        used_hfov = override_hfov
        hfov_source = override_hfov_source or "video-calibrated"
    elif args.hfov is not None:
        used_hfov = args.hfov
        hfov_source = "user-provided"
    elif sun_res["is_sun"] and solar_elev is not None:
        _, auto_hfov = solve_focal_length_from_sun_and_horizon(
            img.shape, orig_first, orig_angle, sun_res["center"], solar_elev
        )
        if auto_hfov is not None and 20.0 <= auto_hfov <= 165.0:
            used_hfov = auto_hfov
            hfov_source = "auto-calibrated (sun+horizon)"
        else:
            used_hfov = 78.0
            hfov_source = "default fallback"
    else:
        used_hfov = 78.0
        hfov_source = "default fallback"

    pointing = compute_frame_center_pointing(
        img.shape,
        orig_first,
        orig_angle,
        sun_res,
        hfov_deg=used_hfov,
        hfov_source=hfov_source,
        solar_azimuth_deg=solar_az,
        solar_elevation_deg=solar_elev,
        force_bearing=args.force_sun_bearing,
    )

    sun_preview_img, sun_diag_img = render_detection_images(
        img, orig_sky_mask, orig_horizon_y, orig_first, orig_last, sun_res, pointing
    )

    sun_preview_path = os.path.join(SUN_OUT_PATH, "sun_detection_preview.jpg")
    sun_diag_path = os.path.join(SUN_OUT_PATH, "sun_smoothed_sky_map.jpg")
    sun_report_path = os.path.join(SUN_OUT_PATH, "sun_and_compass_report.txt")

    cv2.imwrite(sun_preview_path, sun_preview_img)
    cv2.imwrite(sun_diag_path, sun_diag_img)

    s_cx, s_cy = sun_res["center"]
    sr, sg, sb = sun_res["rgb"]
    subs = sun_res["subscores"]

    if pointing["center_azimuth_deg"] is not None:
        compass_block = (
            f"Frame Center Compass Bearing: {pointing['center_azimuth_deg']:.2f} deg "
            f"({pointing['compass_abbr']} - {pointing['compass_full']})\n"
            + (
                f"Astronomical Sun Azimuth: {pointing['solar_azimuth_deg']:.2f} deg "
                f"({pointing['sun_compass_abbr']} - {pointing['sun_compass_full']})\n"
                if pointing["solar_azimuth_deg"] is not None
                else ""
            )
        )
    else:
        compass_block = f"Frame Center Compass Bearing: {pointing['status']}\n"

    sun_report = (
        f"Source: {source_label}\n"
        f"Verdict: {sun_res['verdict']}\n"
        f"Sun Present: {'YES' if sun_res['is_sun'] else 'NO'} (Confidence: {sun_res['confidence'] * 100.0:.1f}%)\n"
        f"Sun Candidate Center: ({s_cx}, {s_cy}) [{sun_res['x_pct']:.1f}% from left, {sun_res['y_pct']:.1f}% from top]\n"
        f"Frame Center Pixel: {pointing['frame_center_px']} | Camera HFOV: {pointing['hfov_deg']:.2f} deg ({pointing['hfov_source']})\n"
        f"{compass_block}"
        f"Center Offset vs Sun: {pointing['rel_dir_text']}\n"
        f"Camera Pitch (center vs horizon): {pointing['center_pitch_deg']:+.2f} deg | "
        f"Horizon Roll: {pointing['horizon_roll_deg']:+.2f} deg\n"
        f"Visual Sun Elevation above Horizon: {pointing['visual_sun_elev_deg']:+.2f} deg | "
        f"Astronomical Solar Elevation: {sun_res['astro_note']}\n"
        f"Peak Core Luminance: {sun_res['core_lum']:.1f}/255 | Sky Median: {sun_res['sky_median']:.1f}/255 | "
        f"Spike: +{sun_res['contrast_delta']:.1f}\n"
        f"Local Clipped Core (>=245): {sun_res['local_clipped_pct']:.3f}% of sky\n"
        f"Radial Alignment: {sun_res['radial_alignment']:+.3f} ({sun_res['converging_quads']}/4 quadrants) | "
        f"Falloff: {sun_res['radial_drop']:.1f}\n"
        f"Warm Halo (R - B): {sun_res['warmth_rb']:+.1f} | Glow Aspect Ratio: {sun_res['aspect_ratio']:.2f} | "
        f"Peak RGB: ({sr}, {sg}, {sb})\n"
        f"Subscores -> Core: {subs['core_saturation']:.2f}, Contrast: {subs['contrast_spike']:.2f}, "
        f"Radial: {subs['radial_symmetry']:.2f}, Falloff: {subs['radial_falloff']:.2f}, "
        f"Compactness: {subs['compactness']:.2f}, Halo: {subs['warm_aureole']:.2f}, "
        f"LumGate: {subs['lum_gate']:.2f}, Shape: {subs['shape_factor']:.2f}, AstroGeom: {subs['astro_geom']:.2f}\n"
    )
    with open(sun_report_path, "w", encoding="utf-8") as f:
        f.write(sun_report)

    print("-" * 60)
    print(sun_report.strip())


if __name__ == "__main__":
    args = parse_args()
    input_path = resolve_input_path(args.input_path)
    ext = os.path.splitext(input_path)[1].lower()

    start_dt_utc = None
    solar_elev = None
    solar_az = args.sun_azimuth
    if args.utc is not None:
        start_dt_utc = datetime.fromisoformat(args.utc.replace("Z", "+00:00"))
        if args.lat is not None and args.lon is not None:
            calc_elev, calc_az = compute_solar_position_deg(args.lat, args.lon, start_dt_utc)
            solar_elev = calc_elev
            if solar_az is None:
                solar_az = calc_az

    if not os.path.exists(MODEL_PATH):
        print("Downloading skyseg.onnx...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

    os.makedirs(OUT_PATH, exist_ok=True)
    if not args.no_warm_map:
        os.makedirs(WARM_OUT_PATH, exist_ok=True)
    os.makedirs(SUN_OUT_PATH, exist_ok=True)

    session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])

    if ext in VIDEO_EXTS:
        best_rec, best_pt, calibrated_hfov, hfov_source = process_video_pipeline(
            input_path, session, args, start_dt_utc
        )
        print("-" * 60)
        print(f"Generating full still-image deliverables for keyframe #{best_rec['frame_idx']}...")
        save_still_deliverables(
            best_rec["frame"],
            f"{input_path} [frame #{best_rec['frame_idx']} @ {best_rec['time_sec']:.2f}s]",
            session,
            args,
            solar_elev=best_rec["solar_elev"],
            solar_az=best_rec["solar_az"],
            override_hfov=calibrated_hfov,
            override_hfov_source=hfov_source,
        )
        print("-" * 60)
        warm_line = "" if args.no_warm_map else f"  Sky warm maps     -> {WARM_OUT_PATH}/\n"
        print(
            f"Saved all outputs:\n"
            f"  Drone video & CSV -> {VIDEO_OUT_PATH}/\n"
            f"  Horizon & masks   -> {OUT_PATH}/\n"
            f"{warm_line}"
            f"  Sun & compass     -> {SUN_OUT_PATH}/"
        )
    else:
        img = cv2.imread(input_path)
        if img is None:
            raise FileNotFoundError(f"OpenCV could not read '{input_path}'.")
        save_still_deliverables(
            img,
            input_path,
            session,
            args,
            solar_elev=solar_elev,
            solar_az=solar_az,
        )
        print("-" * 60)
        warm_line = "" if args.no_warm_map else f"  Sky warm maps   -> {WARM_OUT_PATH}/\n"
        print(
            f"Saved all outputs:\n"
            f"  Horizon & masks -> {OUT_PATH}/\n"
            f"{warm_line}"
            f"  Sun & compass   -> {SUN_OUT_PATH}/"
        )