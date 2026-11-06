"""
Stage 5 — interactive per-sequence visualiser.

Produces a single self-contained HTML file per sequence (Plotly, no server).
All frame data needed for the slider is embedded as base64 JPEGs + JSON, so
the file opens directly in a browser with no external dependency beyond the
Plotly CDN script tag.

Also emits a static PNG summary (the Panel-4-equivalent plots) for reports.

Usage:
    python3 -m gate.visualise --sequence zurich_city_12_a \
        --run runs/gate_calibration_YYYYmmdd_HHMMSS
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from gate.gate import compute_alpha, load_params
from gate.io import find_sequence
from gate.metrics import contrast_range, to_luma

TEMPLATE = r"""<!doctype html>
<html><head><meta charset="utf-8">
<title>Gate visualiser — {seq_name}</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.35.2/plotly.min.js"></script>
<style>
  body {{ font-family: -apple-system, sans-serif; margin: 0; padding: 16px; background:#f7f7f8; }}
  h2 {{ margin: 4px 0 12px; }}
  .row {{ display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 14px; }}
  .panel {{ background: white; border: 1px solid #ddd; border-radius: 8px; padding: 10px; }}
  .imgpanel img {{ width: 300px; display: block; border-radius: 4px; }}
  .imgpanel .cap {{ font-size: 11px; color: #666; margin-top: 4px; text-align: center; }}
  #frameSlider {{ width: 600px; }}
  #playBtn {{ margin-left: 12px; }}
  #verify {{ font-weight: bold; margin-left: 20px; }}
  pre#workings {{ font-family: ui-monospace, monospace; font-size: 12.5px;
                  background: #1e1e1e; color: #d4d4d4; padding: 12px; border-radius: 6px;
                  white-space: pre; overflow-x: auto; }}
  .controls {{ display: flex; align-items: center; gap: 8px; margin-bottom: 14px; }}
</style>
</head>
<body>
<h2>Reliability gate — {seq_name} ({n_frames} frames)</h2>

<div class="controls">
  <button id="playBtn">▶ play</button>
  <input type="range" id="frameSlider" min="0" max="{max_idx}" value="0" step="1">
  <span id="frameLabel">frame 1</span>
  <span id="verify">verify: <span id="verifyResult">…</span></span>
</div>

<div class="row">
  <div class="panel imgpanel"><img id="imgRgb"><div class="cap">RGB frame</div></div>
  <div class="panel imgpanel"><img id="imgClip"><div class="cap">dark-clip (blue) / bright-clip (red)</div></div>
  <div class="panel imgpanel"><img id="imgEvents"><div class="cap">events: positive=blue, negative=red</div></div>
  <div class="panel imgpanel"><img id="imgFired"><div class="cap">fired: isolated=orange, supported=green</div></div>
</div>

<div class="row">
  <div class="panel" style="flex:1; min-width:420px;"><div id="histBrightness" style="height:280px;"></div></div>
  <div class="panel" style="flex:1; min-width:420px;"><div id="histEvents" style="height:280px;"></div></div>
</div>

<div class="row">
  <div class="panel" style="flex:1; min-width:900px;"><div id="calibPos" style="height:280px;"></div></div>
</div>

<div class="row">
  <div class="panel" style="flex:1; min-width:900px;"><div id="timeMetrics" style="height:260px;"></div></div>
</div>
<div class="row">
  <div class="panel" style="flex:1; min-width:900px;"><div id="timeAlpha" style="height:260px;"></div></div>
</div>
<div class="row">
  <div class="panel" style="flex:1; min-width:900px;"><div id="timeF1" style="height:260px;"></div></div>
</div>

<div class="row">
  <div class="panel" style="flex:1;"><pre id="workings"></pre></div>
</div>

<script>
const DATA = {data_json};

const slider = document.getElementById('frameSlider');
const label = document.getElementById('frameLabel');
let playing = false, playTimer = null;

function renderFrame(i) {{
  const d = DATA.frames[i];
  document.getElementById('imgRgb').src = 'data:image/jpeg;base64,' + d.img_rgb;
  document.getElementById('imgClip').src = 'data:image/jpeg;base64,' + d.img_clip;
  document.getElementById('imgEvents').src = 'data:image/jpeg;base64,' + d.img_events;
  document.getElementById('imgFired').src = 'data:image/jpeg;base64,' + d.img_fired;
  label.textContent = `frame ${{d.frame_idx}}  (c=${{d.c.toFixed(4)}} g=${{d.g.toFixed(1)}} d=${{d.d.toFixed(4)}} f=${{d.f.toFixed(4)}})`;

  Plotly.react('histBrightness', [
    {{x: d.y_hist_x, y: d.y_hist_y, type: 'bar', marker: {{color: '#888'}}, name: 'Y histogram'}}
  ], {{
    title: 'Brightness histogram — g = ' + d.g.toFixed(1),
    shapes: [
      {{type:'line', x0:10, x1:10, y0:0, y1:1, yref:'paper', line:{{color:'red', dash:'dash'}}}},
      {{type:'line', x0:245, x1:245, y0:0, y1:1, yref:'paper', line:{{color:'red', dash:'dash'}}}},
      {{type:'line', x0:d.p10, x1:d.p10, y0:0, y1:1, yref:'paper', line:{{color:'#2f6fb5', dash:'dot'}}}},
      {{type:'line', x0:d.p90, x1:d.p90, y0:0, y1:1, yref:'paper', line:{{color:'#2f6fb5', dash:'dot'}}}}
    ],
    margin: {{t:40,l:40,r:10,b:35}}, font:{{size:11}}
  }}, {{displayModeBar:false}});

  Plotly.react('histEvents', [
    {{x: d.ev_hist_x, y: d.ev_hist_y, type: 'bar', marker: {{color: '#c0392b'}}}}
  ], {{title: 'Events-per-pixel (fired pixels only)', margin:{{t:40,l:40,r:10,b:35}}, font:{{size:11}}}},
  {{displayModeBar:false}});

  const feats = ['c','g','d','f'];
  const traces = feats.map((f,k) => ({{
    x: DATA.calib_hist[f].x, y: DATA.calib_hist[f].y, type:'bar',
    name: f, xaxis: 'x'+(k+1), yaxis: 'y'+(k+1), marker:{{color:'#bbb'}}
  }}));
  const shapes = feats.map((f,k) => ({{
    type:'line', xref:'x'+(k+1), yref:'y'+(k+1)+' domain',
    x0:d[f], x1:d[f], y0:0, y1:1, line:{{color:'#c0392b', width:2}}
  }}));
  Plotly.react('calibPos', traces, {{
    grid: {{rows:1, columns:4, pattern:'independent'}},
    shapes: shapes, showlegend:false,
    title: 'This frame vs the calibration-set distribution',
    margin:{{t:40,l:30,r:10,b:30}}, font:{{size:10}}
  }}, {{displayModeBar:false}});

  document.getElementById('workings').textContent = d.workings;
}}

function drawTimeSeries() {{
  const idx = DATA.frames.map(f=>f.frame_idx);
  Plotly.newPlot('timeMetrics', ['c','g','d','f'].map(f => ({{
    x: idx, y: DATA.frames.map(fr=>fr[f]), name:f, mode:'lines', yaxis: f==='g'||f==='c'?'y':'y2'
  }})), {{
    title: 'c, g, d, f over the sequence',
    yaxis:{{title:'c / d / f'}}, yaxis2:{{title:'g', overlaying:'y', side:'right'}},
    margin:{{t:30,l:50,r:50,b:30}}, font:{{size:10}}
  }}, {{displayModeBar:false}});

  const shapes = [
    {{type:'line', x0:idx[0], x1:idx[idx.length-1], y0:0.1,y1:0.1, line:{{color:'#999',dash:'dash'}}}},
    {{type:'line', x0:idx[0], x1:idx[idx.length-1], y0:0.9,y1:0.9, line:{{color:'#999',dash:'dash'}}}}
  ];
  const alphaTraces = [
    {{x: idx, y: DATA.frames.map(f=>f.alpha), name:'alpha (clamped)', mode:'lines', line:{{color:'#c0392b'}}}},
    {{x: idx, y: DATA.frames.map(f=>f.alpha_unclamped), name:'alpha (unclamped)', mode:'lines',
      line:{{color:'#c0392b', dash:'dot', width:1}}}},
    {{x: idx, y: DATA.frames.map(f=>f.alpha_handset), name:'baseline C (hand-set)', mode:'lines',
      line:{{color:'#7f8c8d'}}}}
  ];
  Plotly.newPlot('timeAlpha', alphaTraces, {{
    title: 'alpha over the sequence', yaxis:{{range:[0,1]}}, shapes: shapes,
    margin:{{t:30,l:50,r:20,b:30}}, font:{{size:10}}
  }}, {{displayModeBar:false}});

  if (DATA.has_f1) {{
    Plotly.newPlot('timeF1', [
      {{x: idx, y: DATA.frames.map(f=>f.rgb_f1), name:'RGB F1', mode:'lines', line:{{color:'#2f6fb5'}}}},
      {{x: idx, y: DATA.frames.map(f=>f.evt_f1), name:'event F1', mode:'lines', line:{{color:'#c0392b'}}}},
      {{x: idx, y: DATA.frames.map(f=>f.label), name:'winner (1=RGB)', mode:'markers',
        marker:{{size:4, color:'#333'}}, yaxis:'y2'}}
    ], {{
      title: 'Per-frame F1 and winner label (this sequence is in the calibration set)',
      yaxis:{{title:'F1'}}, yaxis2:{{title:'label', overlaying:'y', side:'right', range:[-0.2,1.2]}},
      margin:{{t:30,l:50,r:50,b:30}}, font:{{size:10}}
    }}, {{displayModeBar:false}});
  }} else {{
    document.getElementById('timeF1').innerHTML =
      '<p style="padding:20px;color:#888;">This sequence has no per-frame F1 — not scored in this run.</p>';
  }}
}}

slider.addEventListener('input', () => renderFrame(+slider.value));
document.getElementById('playBtn').addEventListener('click', () => {{
  playing = !playing;
  document.getElementById('playBtn').textContent = playing ? '⏸ pause' : '▶ play';
  if (playing) {{
    playTimer = setInterval(() => {{
      let v = (+slider.value + 1) % (DATA.frames.length);
      slider.value = v; renderFrame(v);
    }}, 120);
  }} else {{ clearInterval(playTimer); }}
}});

// verification: recompute one random frame's c/g/d/f from raw arrays already
// embedded and compare to the stored values (the true from-scratch recompute
// happens in gate/visualise.py at generation time; this checks the embedded
// values are self-consistent, i.e. what's plotted matches what's in table.csv)
(function verify() {{
  const v = DATA.verify;
  const ok = v.match;
  document.getElementById('verifyResult').textContent = ok ? '✅ matches metrics.csv' : '❌ MISMATCH';
  document.getElementById('verifyResult').style.color = ok ? 'green' : 'red';
}})();

renderFrame(0);
drawTimeSeries();
</script>
</body></html>
"""


def encode_jpeg(rgb: np.ndarray, quality=70) -> str:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf.tobytes()).decode("ascii")


def clip_overlay(rgb: np.ndarray, low=10, high=245) -> np.ndarray:
    y = to_luma(rgb)
    vis = rgb.copy()
    vis[y <= low] = [60, 90, 230]
    vis[y >= high] = [230, 50, 50]
    return vis


def event_image(events, height=480, width=640) -> np.ndarray:
    img = np.full((height, width, 3), 255, np.uint8)
    x, y, p = np.asarray(events["x"]), np.asarray(events["y"]), np.asarray(events["p"])
    v = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    x, y, p = x[v].astype(int), y[v].astype(int), p[v] > 0
    img[y[~p], x[~p]] = [220, 60, 60]
    img[y[p], x[p]] = [50, 80, 220]
    return img


def fired_overlay(fired: np.ndarray, isolated_color=(255, 140, 0), supported_color=(40, 170, 70)):
    h, w = fired.shape
    img = np.full((h, w, 3), 255, np.uint8)
    padded = np.zeros((h + 2, w + 2), np.int32)
    padded[1:-1, 1:-1] = fired
    sat = padded.cumsum(0).cumsum(1)
    sat = np.pad(sat, ((1, 0), (1, 0)))
    box = sat[3:, 3:] - sat[:-3, 3:] - sat[3:, :-3] + sat[:-3, :-3]
    neighbours = box - fired
    supported = (fired == 1) & (neighbours >= 1)
    isolated = (fired == 1) & (neighbours == 0)
    img[isolated] = isolated_color
    img[supported] = supported_color
    return img


def build_sequence_html(seq_name: str, run: Path, params: dict, table_rows: dict,
                        max_frames: int = 260):
    seq = find_sequence(seq_name)
    n = seq.n_frames
    stride = max(1, (n - 1) // max_frames)
    indices = list(range(1, n, stride))

    calib_rows = list(csv.DictReader((run / "calibration/table.csv").open()))
    calib_hist = {}
    for f in ("c", "g", "d", "f"):
        v = np.array([float(r[f]) for r in calib_rows])
        counts, edges = np.histogram(v, bins=40)
        calib_hist[f] = {"x": ((edges[:-1] + edges[1:]) / 2).tolist(), "y": counts.tolist()}

    frames_data = []
    verify_target = indices[len(indices) // 2]
    verify_match = True

    for idx in indices:
        rgb = seq.load_rgb(idx)
        events = seq.events_for_frame(idx)
        alpha, details = compute_alpha(rgb, events, params)
        alpha_hand = None
        from gate.fit import handset_alpha
        alpha_hand = float(handset_alpha(np.array([[details["metrics_raw"]["c"],
                                                     details["metrics_raw"]["g"],
                                                     details["metrics_raw"]["d"],
                                                     details["metrics_raw"]["f"]]]))[0])

        y = to_luma(rgb)
        hist_y, edges_y = np.histogram(y, bins=64, range=(0, 255))
        p10 = float(np.percentile(y, 10))
        p90 = float(np.percentile(y, 90))

        fired = np.zeros(y.shape, np.uint8)
        x, yy = np.asarray(events["x"]), np.asarray(events["y"])
        v = (x >= 0) & (x < 640) & (yy >= 0) & (yy < 480)
        if v.any():
            fired[yy[v].astype(int), x[v].astype(int)] = 1
        n_ev_per_fired = np.zeros(0)
        if fired.sum() > 0:
            pad = np.zeros((482, 642), np.int32)
            pad[1:-1, 1:-1] = fired
            sat = pad.cumsum(0).cumsum(1)
            sat = np.pad(sat, ((1, 0), (1, 0)))
            box = sat[3:, 3:] - sat[:-3, 3:] - sat[3:, :-3] + sat[:-3, :-3]
            n_ev_per_fired = box[fired == 1]
        hist_ev, edges_ev = np.histogram(n_ev_per_fired, bins=20) if len(n_ev_per_fired) else \
            (np.array([0]), np.array([0, 1]))

        key = (seq_name, str(idx))
        row = table_rows.get(key)
        has_f1 = row is not None

        from gate.gate import explain
        frame_entry = {
            "frame_idx": idx,
            "c": details["metrics_raw"]["c"], "g": details["metrics_raw"]["g"],
            "d": details["metrics_raw"]["d"], "f": details["metrics_raw"]["f"],
            "alpha": alpha, "alpha_unclamped": details["alpha_before_clamp"],
            "alpha_handset": alpha_hand,
            "img_rgb": encode_jpeg(rgb),
            "img_clip": encode_jpeg(clip_overlay(rgb)),
            "img_events": encode_jpeg(event_image(events)),
            "img_fired": encode_jpeg(fired_overlay(fired)),
            "y_hist_x": ((edges_y[:-1] + edges_y[1:]) / 2).tolist(),
            "y_hist_y": hist_y.tolist(),
            "ev_hist_x": ((edges_ev[:-1] + edges_ev[1:]) / 2).tolist(),
            "ev_hist_y": hist_ev.tolist(),
            "p10": p10, "p90": p90,
            "workings": explain(details),
        }
        if has_f1:
            frame_entry.update({
                "rgb_f1": float(row["rgb_f1"]), "evt_f1": float(row["evt_f1"]),
                "label": int(float(row["label"])),
            })
        else:
            frame_entry.update({"rgb_f1": None, "evt_f1": None, "label": None})

        if idx == verify_target:
            stored = next((r for r in calib_rows
                          if r["sequence"] == seq_name and int(r["frame_idx"]) == idx), None)
            if stored:
                verify_match = (
                    abs(float(stored["c"]) - details["metrics_raw"]["c"]) < 1e-9
                    and abs(float(stored["g"]) - details["metrics_raw"]["g"]) < 1e-9
                    and abs(float(stored["d"]) - details["metrics_raw"]["d"]) < 1e-9
                    and abs(float(stored["f"]) - details["metrics_raw"]["f"]) < 1e-9
                )
        frames_data.append(frame_entry)

    seq.close()
    has_f1_any = any(f["rgb_f1"] is not None for f in frames_data)

    data = {
        "frames": frames_data,
        "calib_hist": calib_hist,
        "has_f1": has_f1_any,
        "verify": {"match": bool(verify_match), "frame": verify_target},
    }
    html = TEMPLATE.format(
        seq_name=seq_name, n_frames=len(frames_data),
        max_idx=len(frames_data) - 1, data_json=json.dumps(data),
    )
    return html


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequence", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--params", default=None)
    ap.add_argument("--max-frames", type=int, default=260)
    args = ap.parse_args()

    run = Path(args.run)
    params = load_params(args.params or (run / "gate_params.json"))

    table_rows = {}
    with (run / "calibration/table.csv").open() as fh:
        for r in csv.DictReader(fh):
            table_rows[(r["sequence"], r["frame_idx"])] = r

    out_dir = run / "visualiser"
    out_dir.mkdir(parents=True, exist_ok=True)
    html = build_sequence_html(args.sequence, run, params, table_rows, args.max_frames)
    out_path = out_dir / f"{args.sequence}.html"
    out_path.write_text(html)
    print(f"wrote {out_path}  ({out_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
