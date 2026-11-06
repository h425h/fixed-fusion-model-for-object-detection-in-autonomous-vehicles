"""
Render a 1x3 comparison video (RGB | Event | Fusion) for one DSEC sequence.

Each panel shows that modality's own input and its own trained model's
predictions, with DSEC ground-truth boxes overlaid for comparison.

  ground truth : #00FF00  thin, dashed
  predictions  : #FFD700  thick, solid, with class + confidence

Usage:
  python3 scripts/render_demo_video.py <split> <sequence> <start_frame> <n_frames> <out.mp4>
"""
import sys, warnings
from pathlib import Path
import numpy as np
import h5py, hdf5plugin  # noqa: F401
import cv2, torch

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import DEFAULT_CFG
from ultralytics.utils.nms import non_max_suppression

REPO = Path(__file__).resolve().parent.parent
H, W, NC = 480, 640, 8
CLASS_NAMES = ["pedestrian", "rider", "car", "bus", "truck",
               "bicycle", "motorcycle", "train"]
GT_COLOR   = (0, 255, 0)      # #00FF00 BGR
PRED_COLOR = (0, 215, 255)    # #FFD700 BGR
CONF_THRES = 0.25
FPS = 20

# ---------------------------------------------------------------- models
def build(modality):
    m = DetectionModel(cfg="yolo11s.yaml", ch={"rgb": 3, "event": 2}[modality],
                       nc=NC, verbose=False)
    m.args = DEFAULT_CFG
    return m


class Fusion(torch.nn.Module):
    def __init__(self):
        super().__init__()
        rgb, evt = build("rgb"), build("event")
        self.rgbBackboneNeck = torch.nn.ModuleList(rgb.model[:23])
        self.eventBackboneNeck = torch.nn.ModuleList(evt.model[:23])
        self.detect = rgb.model[23]
        self.model = torch.nn.ModuleList([self.detect])

    @staticmethod
    def _fwd(layers, x):
        y = []
        for L in layers:
            if L.f != -1:
                x = y[L.f] if isinstance(L.f, int) else [x if j == -1 else y[j] for j in L.f]
            x = L(x); y.append(x if L.i in range(23) else None)
        return y[16], y[19], y[22]

    def forward(self, rgb, evt):
        r3, r4, r5 = self._fwd(self.rgbBackboneNeck, rgb)
        e3, e4, e5 = self._fwd(self.eventBackboneNeck, evt)
        return self.detect([0.5*r3+0.5*e3, 0.5*r4+0.5*e4, 0.5*r5+0.5*e5])


def load(modality, ckpt):
    sd = torch.load(REPO / "models" / ckpt, map_location="cpu", weights_only=False)["model"]
    m = Fusion() if modality == "fusion" else build(modality)
    miss, unexp = m.load_state_dict(sd, strict=False)
    assert not miss and not unexp, f"{modality}: {len(miss)} missing / {len(unexp)} unexpected"
    return m.eval()


# ---------------------------------------------------------------- drawing
def dashed_rect(img, p1, p2, colour, thick=1, dash=7):
    x1, y1 = p1; x2, y2 = p2
    for x in range(x1, x2, dash * 2):
        cv2.line(img, (x, y1), (min(x + dash, x2), y1), colour, thick)
        cv2.line(img, (x, y2), (min(x + dash, x2), y2), colour, thick)
    for y in range(y1, y2, dash * 2):
        cv2.line(img, (x1, y), (x1, min(y + dash, y2)), colour, thick)
        cv2.line(img, (x2, y), (x2, min(y + dash, y2)), colour, thick)


def place_label(text, x, y, taken, img_w, img_h, fs=0.42, th=1):
    """Find a non-overlapping spot for a label; returns (x,y,w,h)."""
    (tw, tht), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
    bw, bh = tw + 6, tht + 6
    for dx, dy in [(0, -2), (0, bh + 2), (bw + 3, -2), (-bw - 3, -2),
                   (0, -bh - 6), (bw + 3, bh + 2), (-bw - 3, bh + 2), (0, bh * 2 + 6)]:
        cx = int(np.clip(x + dx, 0, img_w - bw))
        cy = int(np.clip(y + dy, bh, img_h - 2))
        box = (cx, cy - bh, cx + bw, cy)
        if not any(box[0] < t[2] and box[2] > t[0] and box[1] < t[3] and box[3] > t[1]
                   for t in taken):
            taken.append(box)
            return cx, cy, bw, bh, tw, tht
    cx = int(np.clip(x, 0, img_w - bw)); cy = int(np.clip(y, bh, img_h - 2))
    taken.append((cx, cy - bh, cx + bw, cy))
    return cx, cy, bw, bh, tw, tht


def draw_label(img, text, x, y, colour, taken, fs=0.42):
    cx, cy, bw, bh, tw, tht = place_label(text, x, y, taken, img.shape[1], img.shape[0], fs)
    cv2.rectangle(img, (cx, cy - bh), (cx + bw, cy), colour, -1)
    cv2.putText(img, text, (cx + 3, cy - 4), cv2.FONT_HERSHEY_SIMPLEX, fs,
                (0, 0, 0), 1, cv2.LINE_AA)


def event_rgb(x, y, p):
    c = np.full((H, W, 3), 255, np.uint8)
    v = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    x, y, p = x[v].astype(np.int64), y[v].astype(np.int64), p[v] > 0
    c[y[~p], x[~p]] = (90, 90, 235)     # negative -> red
    c[y[p],  x[p]]  = (235, 120, 70)    # positive -> blue
    return c


# ---------------------------------------------------------------- main
def main():
    split, seq, start, nframes, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5])
    d = REPO / "dsec" / split / seq
    ts = np.genfromtxt(d / "images/timestamps.txt", dtype="int64")
    tracks = np.load(d / "object_detections/left/tracks.npy")
    imgs = sorted(p for p in (d / "images/left/distorted").glob("*.png")
                  if not p.name.startswith("."))
    h5 = h5py.File(d / "events/left/events.h5", "r")
    m2i = h5["ms_to_idx"]; toff = int(h5["t_offset"][()]) if "t_offset" in h5 else 0
    mx = len(m2i) - 1

    print("loading models…")
    models = {"rgb": load("rgb", "rgb_best.pt"),
              "event": load("event", "event_best.pt"),
              "fusion": load("fusion", "fixed_fusion_best.pt")}

    PANEL_W, PANEL_H = W, H
    HDR, LEG, GAP, MARG = 46, 34, 8, 10
    out_w = MARG*2 + PANEL_W*3 + GAP*2
    out_h = MARG + HDR + PANEL_H + LEG + MARG
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"avc1"), FPS, (out_w, out_h))
    if not vw.isOpened():
        vw = cv2.VideoWriter(str(out.with_suffix(".mp4")),
                             cv2.VideoWriter_fourcc(*"mp4v"), FPS, (out_w, out_h))

    end = min(start + nframes, len(imgs))
    print(f"{seq}: frames {start}–{end} ({(end-start)/FPS:.0f}s) -> {out.name}")

    with torch.no_grad():
        for fi in range(max(1, start), end):
            bgr = cv2.imread(str(imgs[fi]))
            rgb_t = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)) \
                        .permute(2, 0, 1).float().div(255).unsqueeze(0)

            t0, t1 = int(ts[fi-1]), int(ts[fi])
            a = min(max(0, (t0-toff)//1000), mx); b = min(max(0, (t1-toff)//1000+1), mx)
            ev = h5["events"]; i0, i1 = int(m2i[a]), int(m2i[b])
            et = ev["t"][i0:i1].astype(np.int64) + toff
            k = (et >= t0) & (et <= t1)
            ex, ey, ep = ev["x"][i0:i1][k], ev["y"][i0:i1][k], ev["p"][i0:i1][k]

            v = (ex >= 0) & (ex < W) & (ey >= 0) & (ey < H)
            xs, ys, ps = ex[v].astype(np.int64), ey[v].astype(np.int64), ep[v]
            ch = (~(ps > 0)).astype(np.int64)
            cnt = np.bincount((ch*H + ys)*W + xs, minlength=2*H*W).astype(np.float32)
            hist = torch.from_numpy(cnt.reshape(2, H, W)).log1p()
            hist = (hist / (hist.amax(dim=(1, 2), keepdim=True) + 1e-6)).unsqueeze(0)

            evt_vis = event_rgb(ex, ey, ep)
            fus_vis = cv2.addWeighted(bgr, 0.5, evt_vis, 0.5, 0)

            s = np.searchsorted(tracks["t"], ts[fi], side="left")
            e = np.searchsorted(tracks["t"], ts[fi], side="right")
            gt = tracks[s:e]

            panels = []
            for name, base in (("rgb", bgr), ("event", evt_vis), ("fusion", fus_vis)):
                img = base.copy()
                taken = []
                for t in gt:
                    x1, y1 = int(max(0, t["x"])), int(max(0, t["y"]))
                    x2, y2 = int(min(W, t["x"]+t["w"])), int(min(H, t["y"]+t["h"]))
                    if x2-x1 <= 0 or y2-y1 <= 0: continue
                    dashed_rect(img, (x1, y1), (x2, y2), GT_COLOR, 2, 9)
                    if (x2-x1)*(y2-y1) >= 900:
                        draw_label(img, CLASS_NAMES[int(t["class_id"])], x1, y2, GT_COLOR, taken, 0.38)
                if name == "fusion":
                    pred = models[name](rgb_t, hist)
                else:
                    pred = models[name](rgb_t if name == "rgb" else hist)
                det = non_max_suppression(pred, conf_thres=CONF_THRES, iou_thres=0.6, nc=NC)[0]
                for row in det.cpu().numpy():
                    x1, y1, x2, y2, cf, cl = (int(row[0]), int(row[1]), int(row[2]),
                                              int(row[3]), float(row[4]), int(row[5]))
                    cv2.rectangle(img, (x1, y1), (x2, y2), PRED_COLOR, 2)
                    draw_label(img, f"{CLASS_NAMES[cl]} {cf:.2f}", x1, y1, PRED_COLOR, taken, 0.42)
                panels.append(img)

            canvas = np.full((out_h, out_w, 3), 22, np.uint8)
            titles = ["RGB", "Event", "Fusion"]
            subs = ["RGB input  |  RGB model", "Event input  |  Event model",
                    "RGB+Event 50/50  |  Fusion model"]
            for i, (p, ti, sb) in enumerate(zip(panels, titles, subs)):
                x = MARG + i*(PANEL_W+GAP)
                canvas[MARG+HDR:MARG+HDR+PANEL_H, x:x+PANEL_W] = p
                cv2.rectangle(canvas, (x, MARG+HDR), (x+PANEL_W, MARG+HDR+PANEL_H), (90, 90, 90), 1)
                cv2.putText(canvas, ti, (x+4, MARG+22), cv2.FONT_HERSHEY_SIMPLEX,
                            0.72, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(canvas, sb, (x+4, MARG+40), cv2.FONT_HERSHEY_SIMPLEX,
                            0.44, (185, 185, 185), 1, cv2.LINE_AA)

            ly = out_h - MARG - 10
            cv2.putText(canvas, f"{seq}   frame {fi}   ({split} split)", (MARG, ly),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46, (190, 190, 190), 1, cv2.LINE_AA)
            lx = MARG + 430
            dashed_rect(canvas, (lx, ly-10), (lx+30, ly+2), GT_COLOR, 1, 5)
            cv2.putText(canvas, "DSEC ground truth", (lx+36, ly), cv2.FONT_HERSHEY_SIMPLEX,
                        0.46, GT_COLOR, 1, cv2.LINE_AA)
            lx += 210
            cv2.rectangle(canvas, (lx, ly-10), (lx+30, ly+2), PRED_COLOR, 2)
            cv2.putText(canvas, f"Model prediction (conf >= {CONF_THRES})", (lx+36, ly),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46, PRED_COLOR, 1, cv2.LINE_AA)

            vw.write(canvas)
            if (fi - start) % 50 == 0:
                print(f"  frame {fi}/{end}")

    vw.release(); h5.close()
    print(f"done -> {out}  ({out_w}x{out_h})")


if __name__ == "__main__":
    main()
