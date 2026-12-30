# Sun Compass: heading estimation from a single camera frame

> **Proof of concept.** This is a hackathon prototype, not a validated navigation or defence tool. Do not rely on its output for real decisions.

Built by a team of two during the NASA Space Apps Challenge, for a task proposed by a Ukrainian brigade: given a frame from a captured enemy FPV drone video feed, find the Sun and estimate which direction the drone is facing.

## How it works

1. **Sky segmentation.** The pretrained [skyseg](https://huggingface.co/JianyuanWang/skyseg) ONNX model separates sky from ground.
2. **Horizon fit.** A line is fitted to the sky/ground boundary, which gives the camera roll and pitch.
3. **Sun detection.** Bright sky regions are scored with heuristics (brightness, contrast, glow shape, position relative to the horizon).
4. **Solar position.** The Sun's azimuth and elevation are calculated from latitude, longitude and time.
5. **Heading.** The Sun's horizontal offset from the frame centre is combined with the solar azimuth. If the camera field of view (HFOV) is unknown, it is estimated from the solar elevation and the horizon.

**Inputs:** an image, plus the approximate location and time of capture (or a known solar azimuth via `--sun-azimuth`). The image alone gives only a direction relative to the Sun.

## Usage

Requires Python 3.10+.

```bash
pip install opencv-python numpy onnxruntime

python main.py --no-noise path/to/frame.jpg \
    --utc 2026-11-14T13:46:00+02:00 --lat <LAT> --lon <LON>
```

The model file (`skyseg.onnx`, about 170 MB) is downloaded on the first run. Results are written to `out/`.

Useful options: `--hfov`, `--sun-azimuth`, `--no-warm-map`. Without `--no-noise`, the script also runs a noise/denoise robustness test on the horizon angle.

## Example

### 1. Horizon line

![Detected horizon line](out/original_horizon_line_preview.jpg)

Estimated roll: **-3.62°**.

### 2. Sky warm map

![Sky brightness map](out/warm/warm_map_full.jpg)

Brightness of the sky only, with the brightest zone outlined. This is a diagnostic view; the Sun detector scores its candidates separately.

### 3. Sun detection and heading

![Sun detection preview](out/sun/sun_detection_preview.jpg)

![Smoothed sky map](out/sun/sun_smoothed_sky_map.jpg)

| Result | Value |
| --- | --- |
| Verdict | Sun detected (diffused / cloud-veiled) |
| Detector score | 66.7% (heuristic, not a calibrated probability) |
| Calculated solar azimuth | 231.89° (SW) |
| Estimated HFOV | 65.36° |
| Estimated camera heading | 239.98° (WSW) |

The heading has **not been checked against a compass or other ground truth**. The visual and astronomical Sun elevations match exactly (8.75°) because the HFOV was chosen to make them match, so this is not evidence of accuracy.

## Limitations

- The result is where the **camera** points, which may differ from the drone's direction of travel.
- A pinhole camera model is assumed. Lens distortion, common on FPV cameras, is not corrected.
- Needs a visible Sun or its glow, and a detectable horizon for reliable geometry.
- A wrong time or location gives a wrong heading.
- Detector thresholds are hand-tuned and have not been evaluated on a labelled dataset.
- The test example is a clean photo; noisy, compressed analogue video is much harder.

## Development note

This prototype was written largely with AI coding assistants. Treat the code as experimental.
