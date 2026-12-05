"""Qualitative reel: camera frame + beam-SNR trace + onset countdown."""

from __future__ import annotations

from pathlib import Path

import numpy as np

BG = (16, 18, 22)
FG = (232, 236, 242)
MUTED = (140, 148, 160)
ACCENT = (64, 196, 255)
WARN = (255, 96, 96)
OK = (86, 214, 140)


def _font(size: int):
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10
        return ImageFont.load_default()


def _compose(
    cam_frame: np.ndarray,
    snr_window: np.ndarray,
    prob_window: np.ndarray,
    t_ms: float,
    onset_ms: float | None,
    alarm: bool,
    lead_ms: float,
    size=(640, 320),
) -> object:
    from PIL import Image, ImageDraw

    w, h = size
    canvas = Image.new("RGB", size, BG)
    draw = ImageDraw.Draw(canvas)
    cam_size = h
    cam = Image.fromarray(np.asarray(cam_frame, dtype=np.uint8)).resize(
        (cam_size, cam_size), Image.NEAREST
    )
    canvas.paste(cam, (0, 0))
    draw.rectangle([0, 0, cam_size - 1, h - 1], outline=(60, 66, 78))

    px0 = cam_size + 16
    pw = w - px0 - 12
    ph = int(h * 0.52)
    draw.rectangle([px0, 20, px0 + pw, 20 + ph], outline=(60, 66, 78))

    snr = np.asarray(snr_window, dtype=np.float64)
    if snr.size:
        lo = float(np.percentile(snr, 2))
        hi = float(np.percentile(snr, 98)) + 1e-6
        lo = min(lo, hi - 3.0)
        xs = np.linspace(px0 + 4, px0 + pw - 4, snr.size)
        ys = 20 + ph - (snr - lo) / (hi - lo) * (ph - 8) - 4
        pts = [(float(x), float(y)) for x, y in zip(xs, ys)]
        if len(pts) > 1:
            draw.line(pts, fill=ACCENT, width=2)

    # probability bar
    bar_y = 20 + ph + 14
    prob = float(np.nan_to_num(prob_window[-1], nan=0.0)) if prob_window.size else 0.0
    draw.rectangle([px0, bar_y, px0 + pw, bar_y + 16], outline=(60, 66, 78))
    draw.rectangle(
        [px0 + 1, bar_y + 1, px0 + max(2, int(pw * float(np.clip(prob, 0.0, 1.0)))), bar_y + 15],
        fill=WARN if alarm else OK,
    )
    draw.text((px0, bar_y + 20), f"p(blockage) = {prob:.2f}", fill=FG, font=_font(13))

    if onset_ms is None:
        countdown = "no event in view"
        colour = MUTED
    else:
        remaining = onset_ms - t_ms
        if remaining > 0:
            countdown = f"onset in {remaining:4.0f} ms"
            colour = WARN if alarm else FG
        else:
            countdown = f"blocked for {-remaining:4.0f} ms"
            colour = WARN
    draw.text((px0, bar_y + 38), countdown, fill=colour, font=_font(18))
    draw.text(
        (px0, bar_y + 60),
        f"t = {t_ms:6.0f} ms   lead = {lead_ms:.0f} ms",
        fill=MUTED,
        font=_font(12),
    )
    if alarm:
        draw.text((px0, bar_y + 78), "PROACTIVE SWITCH ARMED", fill=WARN, font=_font(12))
    return canvas


def make_event_reel(
    dataset,
    model,
    episode: int,
    out_path: str | Path,
    lead_ms: float = 100.0,
    pre_ms: float = 1200.0,
    post_ms: float = 600.0,
    fps: int = 10,
    alarm_threshold: float | None = None,
    history: int | None = None,
    scale: float = 0.75,
) -> Path:
    """Render one event as an animated GIF with a live countdown.

    A still of the frame at ``onset - lead_ms`` (the moment a correct alarm
    should fire) is written next to the GIF for the montage.
    """

    from PIL import Image

    from .evaluate import episode_probabilities

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    history = history or int(dataset.manifest["config"]["labels"]["history_samples"])
    threshold = float(model_threshold(model)) if alarm_threshold is None else alarm_threshold
    probs, _ = episode_probabilities(model, dataset, episode, lead_ms=lead_ms, history=history)
    events = dataset.events(episode)
    event = events[0] if events else None
    onset = event.onset_ms if event else None
    start = max(0.0, (onset if onset else 0.0) - pre_ms)
    end = (onset if onset else 0.0) + post_ms
    frames_t = np.arange(start, end, 1000.0 / fps)
    images = dataset.episode_images(episode)
    frame_period = float(dataset.manifest["config"]["render"]["frame_period_ms"])
    dt = dataset.sample_period_ms

    frames = []
    key_frame = None
    for t in frames_t:
        i = int(np.clip(round(t / dt), 0, dataset.episodes[episode]["n_samples"] - 1))
        if images is not None:
            fi = int(np.clip(round(t / frame_period), 0, images.shape[0] - 1))
            cam = images[fi]
        else:
            cam = np.zeros((48, 48, 3), dtype=np.uint8)
        lo = max(0, i - history + 1)
        snr_win = dataset.episode_snr(episode)[lo : i + 1].max(axis=1)
        prob_win = probs[lo : i + 1]
        alarm = bool(np.isfinite(probs[i]) and probs[i] >= threshold)
        image = _compose(cam, snr_win, prob_win, t, onset, alarm, lead_ms)
        if scale != 1.0:
            image = image.resize(
                (int(image.width * scale), int(image.height * scale)), Image.LANCZOS
            )
        if key_frame is None and onset is not None and t >= onset - lead_ms:
            key_frame = image.copy()
        frames.append(image.convert("P", palette=0))
    if key_frame is not None:
        key_frame.save(out_path.with_suffix(".png"))
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=int(1000 / fps),
        loop=0,
        optimize=True,
    )
    return out_path


def make_reel(
    dataset,
    model,
    out_dir: str | Path = "artifacts/reel",
    k: int = 6,
    lead_ms: float = 100.0,
    fps: int = 8,
) -> dict:
    """Render the top-``k`` events and stitch them into one demo GIF."""
    from PIL import Image

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    test_eps = [e for e in dataset.split_indices("test") if dataset.events(e)]
    ranked = sorted(
        test_eps,
        key=lambda e: max(ev.peak_db for ev in dataset.events(e)),
        reverse=True,
    )[:k]
    gif_paths = []
    for ep in ranked:
        path = out_dir / f"ep{ep:04d}.gif"
        make_event_reel(dataset, model, ep, path, lead_ms=lead_ms, fps=fps)
        gif_paths.append(path)
    # stitch
    stitched_frames = []
    for path in gif_paths:
        with Image.open(path) as gif:
            for i in range(getattr(gif, "n_frames", 1)):
                gif.seek(i)
                stitched_frames.append(gif.convert("RGB"))
    demo = out_dir / "blockwatch_demo.gif"
    if stitched_frames:
        stitched_frames[0].save(
            demo,
            save_all=True,
            append_images=stitched_frames[1:],
            duration=int(1000 / fps),
            loop=0,
            optimize=True,
        )
    # top-k montage: the frame where a correct alarm should fire
    montage = None
    picks = []
    for path in gif_paths:
        still = path.with_suffix(".png")
        if still.exists():
            with Image.open(still) as img:
                picks.append(img.convert("RGB"))
    if not picks and stitched_frames:
        picks = [stitched_frames[int(i * (len(stitched_frames) - 1) / 5)] for i in range(6)]
    if picks:
        montage = Image.new("RGB", (picks[0].width, picks[0].height * len(picks)))
        for i, frame in enumerate(picks):
            montage.paste(frame, (0, i * frame.height))
        montage.save(out_dir / "topk_montage.png")
    return {
        "episodes": ranked,
        "gifs": [str(p) for p in gif_paths],
        "demo": str(demo) if stitched_frames else None,
        "montage": str(out_dir / "topk_montage.png") if montage is not None else None,
        "n_frames": len(stitched_frames),
    }


def model_threshold(model) -> float:
    threshold = getattr(model, "threshold", None)
    if threshold is not None:
        return float(threshold)
    return 0.5
