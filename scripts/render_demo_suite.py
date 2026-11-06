"""Render the final-presentation demo suite.

Five videos, each a user-story theme rather than a corruption:

  1_baseline_modalities   US1/US2/US3   what each sensor contributes, clean
  2_reliability_gate      US4/US5       indicators -> alpha, under gamma darkening
  3_event_degradation     US6/US18      event dropout
  4_dual_degradation      US18/US22     both sensors degraded at once
  5_severity_response     US4/US8/US10  alpha against corruption severity

Model panels sit in a 2x2; gated videos give the fourth cell to the gate's own
working. Recall and precision are per-frame values drawn as one percentage plot
under each panel.

Everything replays the run directories written by scripts/evaluate_robustness.py,
so no GPU and no model are loaded. Numbers on screen are the logged numbers.

    python scripts/render_demo_suite.py --video all
    python scripts/render_demo_suite.py --video 2_reliability_gate --max-frames 40
"""

import argparse
import csv
import gzip
import subprocess
import sys
import tempfile
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from corruptions.modality import ModalityCorruptor  # noqa: E402
from dataset import CLASS_NAMES, DSECDetection, build_event_histogram  # noqa: E402

EVAL = REPO / "results_drop/Training_Configs_Results/Latest/yolo26s"
RA = EVAL / "randalpha/eval_results"

CLASS_COLORS = [
    (0, 165, 255), (255, 0, 255), (0, 255, 0), (255, 255, 0),
    (0, 0, 255), (255, 128, 0), (0, 255, 255), (255, 255, 255),
]
GT_COLOR = (125, 125, 125)

BG = (22, 22, 22)
PANEL = (33, 33, 33)
ACCENT = (77, 46, 224)         # alpha, #E02E4D
RGB_HUE = (235, 170, 90)       # RGB indicators
EVT_HUE = (70, 150, 235)       # event indicators
REC_HUE = (120, 200, 110)      # recall
PREC_HUE = (235, 180, 90)      # precision
TRACK = (64, 64, 64)

# Severity-ladder traces: deliberately distinct from recall/precision/alpha.
LADDER_COLORS = [(225, 205, 125), (215, 130, 225), (95, 125, 245)]

LABEL_H, BAR_H, GAP, TITLE_H = 30, 40, 10, 56
PLOT_H = 76
PLOT_SPAN = 300

FONT_PATHS = [
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def font(size):
    for p in FONT_PATHS:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


F_BOX = font(14)
F_SM = font(15)
F_UI = font(19)
F_MED = font(22)
F_TITLE = font(26)
F_BIG = font(40)
F_HUGE = font(52)


def ffmpeg_exe():
    from shutil import which
    exe = which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


class Texts:
    """Text queued during cv2 drawing, rendered in one PIL pass per canvas."""

    def __init__(self):
        self.items = []

    def add(self, xy, text, f, color_bgr):
        self.items.append((xy, text, f, color_bgr[::-1]))

    def render(self, canvas):
        img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img)
        for xy, t, f, rgb in self.items:
            d.text(xy, t, font=f, fill=rgb)
        return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


# ------------------------------------------------------------------ data

def load_gate(run, seq):
    p = Path(run) / "gate_log.csv"
    if not p.exists():
        return {}
    out = {}
    with open(p, newline="") as f:
        for r in csv.DictReader(f):
            if r["sequence"] == seq:
                out[int(r["frame"])] = {
                    k: (float(v) if v else 0.0) for k, v in r.items()
                    if k.startswith("q_") or k == "alpha"}
    return out


def load_preds(run, seq, conf, lo, hi):
    b = defaultdict(list)
    with gzip.open(Path(run) / "predictions.csv.gz", "rt", newline="") as f:
        for r in csv.DictReader(f):
            if r["sequence"] != seq:
                continue
            fr = int(r["frame"])
            if lo <= fr <= hi and float(r["conf"]) >= conf:
                b[fr].append((float(r["x1"]), float(r["y1"]), float(r["x2"]),
                              float(r["y2"]), float(r["conf"]), int(float(r["cls"]))))
    return b


def load_targets(run, seq, lo, hi):
    b = defaultdict(list)
    with gzip.open(Path(run) / "targets.csv.gz", "rt", newline="") as f:
        for r in csv.DictReader(f):
            if r["sequence"] != seq:
                continue
            fr = int(r["frame"])
            if lo <= fr <= hi:
                b[fr].append((float(r["x1"]), float(r["y1"]), float(r["x2"]),
                              float(r["y2"]), int(float(r["cls"]))))
    return b


def match_tp(preds, gts, thr=0.5):
    """Greedy, highest confidence first. Returns the true-positive count."""
    if not preds or not gts:
        return 0
    a = np.array([g[:4] for g in gts], float)
    b = np.array([p[:4] for p in preds], float)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    iou = inter / np.maximum(aa[:, None] + bb[None, :] - inter, 1e-9)
    gc = np.array([g[4] for g in gts])
    pc = np.array([p[5] for p in preds])
    iou = np.where(gc[:, None] == pc[None, :], iou, 0.0)
    used, tp = set(), 0
    for j in np.argsort([-p[4] for p in preds]):
        i = int(np.argmax(iou[:, j]))
        if iou[i, j] >= thr and i not in used:
            used.add(i)
            tp += 1
    return tp


def push_metrics(col, tp, npred, ngt):
    """Append this frame's own recall and precision; returns both histories."""
    col["rec"].append(tp / ngt if ngt else 0.0)
    col["prec"].append(tp / npred if npred else 0.0)
    return col["rec"], col["prec"]


# ------------------------------------------------------------------ drawing

def event_rgb(hist):
    pos, neg = hist[0].numpy(), hist[1].numpy()
    img = np.full((*pos.shape, 3), 255, np.uint8)
    p, n = np.clip(pos, 0, 1), np.clip(neg, 0, 1)
    img[..., 0] = np.clip(255 - n * 255, 0, 255)
    img[..., 1] = np.clip(255 - (p + n) * 180, 0, 255)
    img[..., 2] = np.clip(255 - p * 255, 0, 255)
    return img


def rounded(canvas, p1, p2, color, r=6):
    x1, y1 = p1
    x2, y2 = p2
    if x2 - x1 < 2 * r or y2 - y1 < 2 * r:
        cv2.rectangle(canvas, p1, p2, color, -1)
        return
    cv2.rectangle(canvas, (x1 + r, y1), (x2 - r, y2), color, -1)
    cv2.rectangle(canvas, (x1, y1 + r), (x2, y2 - r), color, -1)
    for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r),
                   (x1 + r, y2 - r), (x2 - r, y2 - r)):
        cv2.circle(canvas, (cx, cy), r, color, -1)


def meter(canvas, x, y, w, h, frac, color):
    frac = max(0.0, min(1.0, float(frac)))
    rounded(canvas, (x, y), (x + w, y + h), TRACK, r=h // 2)
    if frac > 0.004:
        rounded(canvas, (x, y), (x + max(h, int(w * frac)), y + h), color, r=h // 2)


def inset(img, texts, origin, frac=0.30, gain=6.0):
    h, w = img.shape[:2]
    iw, ih = int(w * frac), int(h * frac)
    small = cv2.resize(img, (iw, ih), interpolation=cv2.INTER_AREA)
    img[h - ih - 8:h - 8, w - iw - 8:w - 8] = np.clip(
        small.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    cv2.rectangle(img, (w - iw - 8, h - ih - 8), (w - 8, h - 8), (95, 95, 95), 1)
    texts.add((origin[0] + w - iw - 2, origin[1] + h - ih - 6),
              f"x{gain:.0f} view only", F_BOX, (210, 210, 210))


def draw_boxes(img, bs, texts, origin):
    ox, oy = origin
    for x1, y1, x2, y2, conf, cls in bs:
        c = CLASS_COLORS[cls % len(CLASS_COLORS)]
        p1 = (round(x1), round(y1))
        cv2.rectangle(img, p1, (round(x2), round(y2)), c, 2)
        t = f"{CLASS_NAMES[cls]} {conf:.2f}"
        l, tt, r, b = F_BOX.getbbox(t)
        tw, th = r - l, b - tt
        top = max(p1[1] - th - 7, 0)
        cv2.rectangle(img, (p1[0], top), (p1[0] + tw + 8, top + th + 7), c, -1)
        texts.add((ox + p1[0] + 4 - l, oy + top + 3 - tt), t, F_BOX, (0, 0, 0))


def draw_gt(img, gs):
    for x1, y1, x2, y2, _ in gs:
        cv2.rectangle(img, (round(x1), round(y1)), (round(x2), round(y2)), GT_COLOR, 1)


def model_panel(image, preds, gts, title, subtitle, alpha, series, origin, texts,
                use_inset=False, show_alpha_bar=True):
    """Title strip, frame with boxes, then one recall/precision percentage plot."""
    w = image.shape[1]
    ox, oy = origin

    strip = np.full((LABEL_H, w, 3), PANEL, np.uint8)
    texts.add((ox + 10, oy + 4), title, F_MED, (255, 255, 255))
    if subtitle:
        tw = F_MED.getbbox(title)[2]
        texts.add((ox + 18 + tw, oy + 9), subtitle, F_SM, (150, 150, 150))
    ct = f"{len(preds)} / {len(gts)}"
    texts.add((ox + w - F_UI.getbbox(ct)[2] - 10, oy + 5), ct, F_UI, (195, 195, 195))

    frame = image.copy()
    if use_inset:
        inset(frame, texts, (ox, oy + LABEL_H))
    draw_gt(frame, gts)
    draw_boxes(frame, preds, texts, (ox, oy + LABEL_H))

    show_bar = alpha is not None and show_alpha_bar
    row = np.full((PLOT_H + (BAR_H if show_bar else 0), w, 3), BG, np.uint8)
    by = oy + LABEL_H + frame.shape[0]

    px0, px1 = 52, w - 150
    py0, py1 = 12, PLOT_H - 14
    ph = py1 - py0
    rounded(row, (px0 - 8, py0 - 6), (px1 + 8, py1 + 6), (28, 28, 28), r=5)
    for frac, lab in ((1.0, "100"), (0.5, "50"), (0.0, "0")):
        yy = int(py1 - frac * ph)
        cv2.line(row, (px0, yy), (px1, yy), (52, 52, 52), 1)
        texts.add((ox + 14, by + yy - 10), lab, F_BOX, (120, 120, 120))

    def plot(hist, color):
        pts = list(hist)
        if len(pts) < 2:
            return pts[-1] if pts else 0.0
        step = (px1 - px0) / max(len(pts) - 1, 1)
        poly = [(int(px0 + i * step), int(py1 - max(0.0, min(1.0, v)) * ph))
                for i, v in enumerate(pts)]
        cv2.polylines(row, [np.array(poly, np.int32)], False, color, 2, cv2.LINE_AA)
        cv2.circle(row, poly[-1], 4, (255, 255, 255), -1)
        cv2.circle(row, poly[-1], 2, color, -1)
        return pts[-1]

    r_now = plot(series[0], REC_HUE)
    p_now = plot(series[1], PREC_HUE)
    texts.add((ox + px1 + 20, by + py0 - 2), f"recall {r_now * 100:3.0f}%",
              F_SM, REC_HUE)
    texts.add((ox + px1 + 20, by + py0 + 24), f"precision {p_now * 100:3.0f}%",
              F_SM, PREC_HUE)

    if show_bar:
        ay = PLOT_H
        x0, x1 = 86, w - 80
        meter(row, x0, ay + 13, x1 - x0, 14, alpha, ACCENT)
        mid = x0 + (x1 - x0) // 2
        cv2.line(row, (mid, ay + 10), (mid, ay + 31), (130, 130, 130), 1)
        texts.add((ox + 10, by + ay + 8), "alpha", F_SM, (235, 235, 235))
        texts.add((ox + w - 62, by + ay + 7), f"{alpha:.2f}", F_UI, (255, 255, 255))

    return np.vstack([strip, frame, row])


def gate_panel(w, h, ind, history, texts, origin):
    """The gate's live working: indicators -> q_rgb/q_event -> alpha, plus a trace."""
    ox, oy = origin
    p = np.full((h, w, 3), PANEL, np.uint8)
    texts.add((ox + 16, oy + 10), "Deterministic gate", F_TITLE, (255, 255, 255))

    rgb_keys = [("q_brightness", "brightness"), ("q_saturation", "saturation"),
                ("q_contrast", "contrast")]
    evt_keys = [("q_density", "event density")]

    bx, bw = 190, w - 190 - 80
    y = 68

    texts.add((ox + 16, oy + y), "RGB camera", F_UI, RGB_HUE)
    y += 30
    for k, lbl in rgb_keys:
        v = ind.get(k, 0.0)
        texts.add((ox + 30, oy + y - 3), lbl, F_SM, (205, 205, 205))
        meter(p, bx, y, bw, 13, v, RGB_HUE)
        texts.add((ox + bx + bw + 12, oy + y - 3), f"{v:.2f}", F_SM, (240, 240, 240))
        y += 26

    q_rgb = sum(ind.get(k, 0.0) for k, _ in rgb_keys) / len(rgb_keys)
    y += 6
    texts.add((ox + 30, oy + y - 3), "q_rgb  (mean)", F_SM, (255, 255, 255))
    meter(p, bx, y, bw, 15, q_rgb, RGB_HUE)
    texts.add((ox + bx + bw + 12, oy + y - 3), f"{q_rgb:.2f}", F_UI, (255, 255, 255))

    y += 42
    texts.add((ox + 16, oy + y), "Event camera", F_UI, EVT_HUE)
    y += 30
    for k, lbl in evt_keys:
        v = ind.get(k, 0.0)
        texts.add((ox + 30, oy + y - 3), lbl, F_SM, (205, 205, 205))
        meter(p, bx, y, bw, 13, v, EVT_HUE)
        texts.add((ox + bx + bw + 12, oy + y - 3), f"{v:.2f}", F_SM, (240, 240, 240))
        y += 26

    q_evt = sum(ind.get(k, 0.0) for k, _ in evt_keys) / len(evt_keys)
    y += 6
    texts.add((ox + 30, oy + y - 3), "q_event  (mean)", F_SM, (255, 255, 255))
    meter(p, bx, y, bw, 15, q_evt, EVT_HUE)
    texts.add((ox + bx + bw + 12, oy + y - 3), f"{q_evt:.2f}", F_UI, (255, 255, 255))

    y += 46
    cv2.line(p, (16, y - 14), (w - 16, y - 14), (62, 62, 62), 1)
    a = ind.get("alpha", 0.5)
    texts.add((ox + 16, oy + y), "alpha  =  q_rgb / (q_rgb + q_event)", F_SM,
              (175, 175, 175))
    y += 26
    texts.add((ox + 16, oy + y), f"{a:.2f}", F_HUGE, (255, 255, 255))
    texts.add((ox + 118, oy + y + 20), "clamped to [0.1, 0.9]", F_SM, (150, 150, 150))

    y += 74
    meter(p, 16, y, w - 32, 18, a, ACCENT)
    texts.add((ox + 16, oy + y + 24), "all event", F_SM, (150, 150, 150))
    texts.add((ox + w - 16 - F_SM.getbbox("all RGB")[2], oy + y + 24), "all RGB",
              F_SM, (150, 150, 150))

    y += 62
    th = h - y - 18
    if th >= 50 and history:
        rounded(p, (16, y), (w - 16, y + th), (27, 27, 27), r=6)
        for frac, lab in ((0.9, "0.9"), (0.5, "0.5"), (0.1, "0.1")):
            yy = int(y + th - frac * th)
            cv2.line(p, (54, yy), (w - 22, yy), (52, 52, 52), 1)
            texts.add((ox + 20, oy + yy - 10), lab, F_BOX, (125, 125, 125))
        pts = list(history)[-PLOT_SPAN:]
        if len(pts) > 1:
            step = (w - 80) / max(len(pts) - 1, 1)
            poly = [(int(56 + i * step), int(y + th - v * th))
                    for i, v in enumerate(pts)]
            cv2.polylines(p, [np.array(poly, np.int32)], False, ACCENT, 2, cv2.LINE_AA)
            cv2.circle(p, poly[-1], 4, (255, 255, 255), -1)
        texts.add((ox + w - 150, oy + y - 20), "alpha over time", F_SM,
                  (140, 140, 140))
    return p


def title_card(w, h, stories, title, lines):
    """Title, user stories, sequence and split. Nothing else."""
    c = np.full((h, w, 3), BG, np.uint8)
    t = Texts()
    y = h // 2 - 80
    t.add((70, y), stories, F_UI, ACCENT)
    t.add((70, y + 32), title, F_BIG, (255, 255, 255))
    yy = y + 106
    for ln in lines:
        t.add((70, yy), ln, F_MED, (195, 195, 195))
        yy += 36
    return t.render(c)


# ------------------------------------------------------------------ specs

def r(n):
    return RA / n


VIDEOS = {
    "1_baseline_modalities": dict(
        stories="US1 / US2 / US3",
        title="Baseline modalities demo",
        lines=["thun_02_a - test split", "No corruption"],
        banner="No corruption",
        sequence="thun_02_a", lo=3204, hi=3704, corruption="clean", severity=None,
        reference="Clip mAP50   RGB 0.686   Event 0.444   Fixed 0.693   Gate 0.684",
        panels=[
            ("RGB-only", None,
             EVAL / "rgb/eval_results/yolo26s_rgb_test_clean_dd16352", "rgb", False),
            ("Event-only", None,
             EVAL / "event/eval_results/yolo26s_event_test_clean_647f58e", "event", False),
            ("Fixed fusion", "alpha = 0.50",
             r("yolo26s_fusion_test_clean_02deaf2"), "rgb", False),
            ("Deterministic gate", None,
             r("yolo26s_gated_test_clean_02deaf2"), "rgb", True),
        ],
    ),
    "2_reliability_gate": dict(
        stories="US4 / US5",
        title="Deterministic gate demo",
        lines=["zurich_city_12_a - test split",
               "Gamma darkening, severity 2 (I^2.8), applied to RGB"],
        banner="Gamma darkening, severity 2 (I^2.8), applied to RGB",
        sequence="zurich_city_12_a", lo=14483, hi=15047,
        corruption="gamma_darkening", severity=2, use_inset=True, gate=True,
        reference="Clip mAP50   Fixed 0.324   Gate 0.362",
        panels=[
            ("Event-only", None,
             EVAL / "event/eval_results/yolo26s_event_test_clean_647f58e", "event", False),
            ("RGB-only", None,
             EVAL / "rgb/eval_results/yolo26s_rgb_test_gamma_darkening_s2_dd16352",
             "rgb", False),
        ],
        gate_run=r("yolo26s_gated_test_gamma_darkening_s2_02deaf2"),
    ),
    "3_event_degradation": dict(
        stories="US6 / US18",
        title="Event stream degradation",
        lines=["interlaken_01_a - test split",
               "Event dropout, severity 2 (85% of events removed)"],
        banner="Event dropout, severity 2 (85% of events removed)",
        sequence="interlaken_01_a", lo=10344, hi=10944,
        corruption="event_dropout", severity=2, gate=True,
        reference="Clip mAP50   Fixed 0.657   Gate 0.664",
        panels=[
            ("Event-only", None,
             EVAL / "event/eval_results/yolo26s_event_test_event_dropout_s2_647f58e",
             "event", False),
            ("RGB-only", None,
             EVAL / "rgb/eval_results/yolo26s_rgb_test_clean_dd16352", "rgb", False),
        ],
        gate_run=r("yolo26s_gated_test_event_dropout_s2_02deaf2"),
    ),
    "4_dual_degradation": dict(
        stories="US18 / US22",
        title="Dual sensor degradation",
        lines=["zurich_city_12_a - test split",
               "Background noise, severity 2 (0.70 events per pixel)"],
        banner="Background noise, severity 2 (0.70 noise events per pixel)",
        sequence="zurich_city_12_a", lo=14328, hi=14892,
        corruption="background_noise", severity=2, use_inset=True, gate=True,
        reference="Clip mAP50   Fixed 0.670   Gate 0.660",
        panels=[
            ("Event-only", None,
             EVAL / "event/eval_results/yolo26s_event_test_background_noise_s2_647f58e",
             "event", False),
            ("RGB-only", None,
             EVAL / "rgb/eval_results/yolo26s_rgb_test_clean_dd16352", "rgb", False),
        ],
        gate_run=r("yolo26s_gated_test_background_noise_s2_02deaf2"),
    ),
}

LADDER = dict(
    stories="US4 / US8 / US10",
    title="Severity response",
    lines=["zurich_city_15_a - test split",
           "Gamma darkening: clean, severity 1 (I^1.8), severity 2 (I^2.8)"],
    banner="Gamma darkening: clean, severity 1 (I^1.8), severity 2 (I^2.8)",
    sequence="zurich_city_15_a", lo=36, hi=536,
    reference="Mean alpha   clean 0.45   severity 1 0.29   severity 2 0.24",
    columns=[
        ("Clean", None, r("yolo26s_gated_test_clean_02deaf2"), None),
        ("Severity 1", None, r("yolo26s_gated_test_gamma_darkening_s1_02deaf2"), 1),
        ("Severity 2", None, r("yolo26s_gated_test_gamma_darkening_s2_02deaf2"), 2),
    ],
)


# ------------------------------------------------------------------ render

def encode(tmp, out, fps):
    subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-framerate", str(fps),
                    "-i", str(Path(tmp) / "%06d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "20", str(out)], check=True)


def render_grid(key, spec, data_dir, out_dir, conf, fps, max_frames, scale, card_secs):
    seq, lo, hi = spec["sequence"], spec["lo"], spec["hi"]
    corr, sev = spec["corruption"], spec["severity"]
    gated = spec.get("gate", False)

    clean_ds = DSECDetection(data_dir, "test")
    if corr == "clean":
        bad_ds = clean_ds
    else:
        mod = "rgb" if corr in ("gamma_darkening", "overexposure") else "event"
        bad_ds = DSECDetection(data_dir, "test", corruptor=ModalityCorruptor(
            mod, corr, severity=sev, seed=3888))

    rgb_hit = corr in ("gamma_darkening", "overexposure")
    evt_hit = corr in ("event_dropout", "background_noise")

    cols = []
    for title, sub, run, shows, is_gate in spec["panels"]:
        if not Path(run).is_dir():
            raise SystemExit(f"{key}: missing {run}")
        cols.append(dict(title=title, sub=sub, shows=shows, gated=is_gate,
                         preds=load_preds(run, seq, conf, lo, hi),
                         gatelog=load_gate(run, seq) if is_gate else {},
                         rec=deque(maxlen=PLOT_SPAN), prec=deque(maxlen=PLOT_SPAN),
                         tp=0, gt=0))

    gate_log = {}
    if gated:
        gate_log = load_gate(spec["gate_run"], seq)
        cols.append(dict(title="Deterministic gate", sub=None, shows="rgb",
                         gated=True,
                         preds=load_preds(spec["gate_run"], seq, conf, lo, hi),
                         gatelog=gate_log, rec=deque(maxlen=PLOT_SPAN),
                         prec=deque(maxlen=PLOT_SPAN), tp=0, gt=0))

    ref_run = spec.get("gate_run") or spec["panels"][-1][2]
    targets = load_targets(ref_run, seq, lo, hi)

    frames = list(range(lo, hi + 1))
    if max_frames:
        frames = frames[:max_frames]

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{key}.mp4"
    print(f"[{key}] {seq} {lo}-{hi} ({len(frames)}) -> {out}")

    history = deque(maxlen=PLOT_SPAN)
    idx = 0
    with tempfile.TemporaryDirectory() as tmp:
        shape = None
        for n, fr in enumerate(frames):
            cs = clean_ds[fr]
            bs = bad_ds[fr] if corr != "clean" else cs
            rgb_clean = cs["image"]
            rgb_bad = bs["image"] if rgb_hit else rgb_clean
            ev_clean = event_rgb(build_event_histogram(cs["events"]))
            ev_bad = event_rgb(build_event_histogram(bs["events"])) if evt_hit else ev_clean

            gts = targets.get(fr, [])
            if gated:
                history.append(gate_log.get(fr, {}).get("alpha", 0.5))

            cells = []
            for c in cols:
                p = c["preds"].get(fr, [])
                tp = match_tp(p, gts)
                push_metrics(c, tp, len(p), len(gts))
                c["tp"] += tp
                c["gt"] += len(gts)
                if c["shows"] == "rgb":
                    base = rgb_bad if rgb_hit else rgb_clean
                else:
                    base = ev_bad if evt_hit else ev_clean
                a = c["gatelog"].get(fr, {}).get("alpha") if c["gated"] else None
                cells.append((c, base, p, a))

            # measure one panel to learn the cell size, then lay the grid out
            texts = Texts()
            probe = model_panel(cells[0][1], [], [], "x", None, None,
                                (cells[0][0]["rec"], cells[0][0]["prec"]),
                                (0, 0), Texts(), show_alpha_bar=False)
            cell_w, cell_h = probe.shape[1], probe.shape[0]
            if not gated:
                cell_h += BAR_H  # video 1 keeps an alpha bar on its gate panel

            grid_rows = []
            built_row = []
            for i, (c, base, p, a) in enumerate(cells):
                ci, ri = i % 2, i // 2
                ox = ci * (cell_w + GAP)
                oy = TITLE_H + ri * (cell_h + GAP)
                panel = model_panel(
                    base, p, gts, c["title"], c["sub"], a, (c["rec"], c["prec"]),
                    (ox, oy), texts,
                    use_inset=spec.get("use_inset", False) and c["shows"] == "rgb",
                    show_alpha_bar=not gated)
                if panel.shape[0] < cell_h:
                    panel = np.vstack([panel, np.full(
                        (cell_h - panel.shape[0], cell_w, 3), BG, np.uint8)])
                built_row.append(panel)
                if len(built_row) == 2:
                    grid_rows.append(built_row)
                    built_row = []
            if built_row:
                grid_rows.append(built_row)

            if gated:
                gp = gate_panel(cell_w, cell_h, gate_log.get(fr, {}), history, texts,
                                (cell_w + GAP, TITLE_H + cell_h + GAP))
                grid_rows[-1].append(gp)

            strips = []
            for row in grid_rows:
                acc = row[0]
                for b in row[1:]:
                    acc = np.hstack([acc, np.full((cell_h, GAP, 3), BG, np.uint8), b])
                if acc.shape[1] < 2 * cell_w + GAP:
                    acc = np.hstack([acc, np.full(
                        (cell_h, 2 * cell_w + GAP - acc.shape[1], 3), BG, np.uint8)])
                strips.append(acc)
            body = strips[0]
            for st in strips[1:]:
                body = np.vstack([body, np.full((GAP, body.shape[1], 3), BG, np.uint8), st])

            w = body.shape[1]
            header = np.full((TITLE_H, w, 3), BG, np.uint8)
            texts.add((12, 6), spec["title"], F_TITLE, (255, 255, 255))
            texts.add((12, 34), spec["banner"], F_SM, ACCENT)
            ref = spec["reference"]
            texts.add((w - F_SM.getbbox(ref)[2] - 12, 34), ref, F_SM, (150, 150, 150))
            texts.add((w - F_SM.getbbox(spec["stories"])[2] - 12, 10), spec["stories"],
                      F_SM, (150, 150, 150))

            canvas = texts.render(np.vstack([header, body]))
            if scale != 1.0:
                canvas = cv2.resize(canvas, None, fx=scale, fy=scale,
                                    interpolation=cv2.INTER_AREA)
            h2, w2 = canvas.shape[:2]
            canvas = canvas[: h2 - h2 % 2, : w2 - w2 % 2]

            if shape is None:
                shape = canvas.shape
                card = title_card(canvas.shape[1], canvas.shape[0], spec["stories"],
                                  spec["title"], spec["lines"])
                for _ in range(int(card_secs * fps)):
                    cv2.imwrite(str(Path(tmp) / f"{idx:06d}.png"), card)
                    idx += 1

            cv2.imwrite(str(Path(tmp) / f"{idx:06d}.png"), canvas)
            idx += 1
            if (n + 1) % 100 == 0:
                print(f"  {n + 1}/{len(frames)}")

        encode(tmp, out, fps)
    for c in cols:
        print(f"    {c['title']:<22} clip recall {c['tp'] / max(c['gt'], 1) * 100:.1f}%")
    print(f"[{key}] wrote {out}")
    return out


def render_ladder(key, spec, data_dir, out_dir, conf, fps, max_frames, scale, card_secs):
    seq, lo, hi = spec["sequence"], spec["lo"], spec["hi"]
    cols = []
    for title, sub, run, sev in spec["columns"]:
        ds = DSECDetection(data_dir, "test") if sev is None else DSECDetection(
            data_dir, "test", corruptor=ModalityCorruptor(
                "rgb", "gamma_darkening", severity=sev, seed=3888))
        cols.append(dict(title=title, sub=sub, ds=ds,
                         preds=load_preds(run, seq, conf, lo, hi),
                         gatelog=load_gate(run, seq),
                         rec=deque(maxlen=PLOT_SPAN), prec=deque(maxlen=PLOT_SPAN),
                         hist=deque(maxlen=PLOT_SPAN)))
    targets = load_targets(spec["columns"][-1][2], seq, lo, hi)

    frames = list(range(lo, hi + 1))
    if max_frames:
        frames = frames[:max_frames]

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{key}.mp4"
    print(f"[{key}] {seq} {lo}-{hi} ({len(frames)}) -> {out}")

    idx = 0
    with tempfile.TemporaryDirectory() as tmp:
        shape = None
        for n, fr in enumerate(frames):
            gts = targets.get(fr, [])
            texts = Texts()
            panels = []
            for i, c in enumerate(cols):
                img = c["ds"][fr]["image"]
                p = c["preds"].get(fr, [])
                push_metrics(c, match_tp(p, gts), len(p), len(gts))
                a = c["gatelog"].get(fr, {}).get("alpha", 0.5)
                c["hist"].append(a)
                ox = i * (img.shape[1] + GAP)
                panels.append(model_panel(img, p, gts, c["title"], c["sub"], a,
                                          (c["rec"], c["prec"]), (ox, TITLE_H),
                                          texts))
            body = panels[0]
            for p in panels[1:]:
                body = np.hstack([body, np.full((p.shape[0], GAP, 3), BG, np.uint8), p])

            # one tall, narrow trace comparing the three alphas
            w = body.shape[1]
            th = 320
            trace = np.full((th, w, 3), PANEL, np.uint8)
            base_y = TITLE_H + body.shape[0]
            texts.add((24, base_y + 14), "alpha over time", F_MED, (235, 235, 235))
            gx0, gx1 = 190, w - 360
            gy0, gy1 = 52, th - 30
            gh = gy1 - gy0
            rounded(trace, (gx0 - 12, gy0 - 12), (gx1 + 12, gy1 + 12), (27, 27, 27), r=6)
            for frac in (0.9, 0.7, 0.5, 0.3, 0.1):
                yy = int(gy1 - frac * gh)
                cv2.line(trace, (gx0, yy), (gx1, yy), (50, 50, 50), 1)
                texts.add((gx0 - 56, base_y + yy - 11), f"{frac:.1f}", F_SM,
                          (130, 130, 130))
            for ci, c in enumerate(cols):
                pts = list(c["hist"])
                col = LADDER_COLORS[ci]
                if len(pts) > 1:
                    step = (gx1 - gx0) / max(len(pts) - 1, 1)
                    poly = [(int(gx0 + j * step), int(gy1 - v * gh))
                            for j, v in enumerate(pts)]
                    cv2.polylines(trace, [np.array(poly, np.int32)], False, col,
                                  3, cv2.LINE_AA)
                    cv2.circle(trace, poly[-1], 5, (255, 255, 255), -1)
                    cv2.circle(trace, poly[-1], 3, col, -1)
                ly = gy0 + 16 + ci * 38
                cv2.line(trace, (gx1 + 40, ly), (gx1 + 78, ly), col, 5)
                texts.add((gx1 + 92, base_y + ly - 12),
                          f"{c['title']}  {pts[-1]:.2f}", F_MED, col)

            header = np.full((TITLE_H, w, 3), BG, np.uint8)
            texts.add((12, 6), spec["title"], F_TITLE, (255, 255, 255))
            texts.add((12, 34), spec["banner"], F_SM, ACCENT)
            texts.add((w - F_SM.getbbox(spec["reference"])[2] - 12, 34),
                      spec["reference"], F_SM, (150, 150, 150))
            texts.add((w - F_SM.getbbox(spec["stories"])[2] - 12, 10),
                      spec["stories"], F_SM, (150, 150, 150))

            canvas = texts.render(np.vstack([header, body, trace]))
            if scale != 1.0:
                canvas = cv2.resize(canvas, None, fx=scale, fy=scale,
                                    interpolation=cv2.INTER_AREA)
            h2, w2 = canvas.shape[:2]
            canvas = canvas[: h2 - h2 % 2, : w2 - w2 % 2]

            if shape is None:
                shape = canvas.shape
                card = title_card(canvas.shape[1], canvas.shape[0], spec["stories"],
                                  spec["title"], spec["lines"])
                for _ in range(int(card_secs * fps)):
                    cv2.imwrite(str(Path(tmp) / f"{idx:06d}.png"), card)
                    idx += 1
            cv2.imwrite(str(Path(tmp) / f"{idx:06d}.png"), canvas)
            idx += 1
            if (n + 1) % 100 == 0:
                print(f"  {n + 1}/{len(frames)}")
        encode(tmp, out, fps)
    print(f"[{key}] wrote {out}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", default="all")
    ap.add_argument("--data-dir", default=str(REPO / "dsec"))
    ap.add_argument("--out-dir", type=Path, default=REPO / "media/final")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--card-secs", type=float, default=3.0)
    a = ap.parse_args()

    keys = (list(VIDEOS) + ["5_severity_response"]) if a.video == "all" else [a.video]
    for k in keys:
        if k == "5_severity_response":
            render_ladder(k, LADDER, a.data_dir, a.out_dir, a.conf, a.fps,
                          a.max_frames, a.scale, a.card_secs)
        elif k in VIDEOS:
            render_grid(k, VIDEOS[k], a.data_dir, a.out_dir, a.conf, a.fps,
                        a.max_frames, a.scale, a.card_secs)
        else:
            raise SystemExit(f"unknown video {k!r}")


if __name__ == "__main__":
    main()
