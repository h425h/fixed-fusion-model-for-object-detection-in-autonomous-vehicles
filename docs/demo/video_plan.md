# Client Demo Video Plan

All numbers are **test split**, checkpoint `02deaf2` (`randalpha/best.pt`).
Frames in `gate_log.csv` / `predictions.csv.gz` are **global across the split**;
subtract the sequence offset to get the on-disk `%06d.png` index (+1 for front sync).

## Sequence offsets (global -> local)

| sequence | global range | offset | imgs |
|---|---|---|---|
| zurich_city_15_a | 0-1237 | 0 | 1239 |
| zurich_city_13_a | 1238-1615 | 1238 | 379 |
| zurich_city_13_b | 1616-1929 | 1616 | 315 |
| thun_01_a | 1930-2125 | 1930 | 197 |
| thun_01_b | 2126-3203 | 2126 | 1079 |
| thun_02_a | 3204-7103 | 3204 | 3901 |
| interlaken_00_a | 7104-8245 | 7104 | 1143 |
| interlaken_00_b | 8246-9861 | 8246 | 1617 |
| interlaken_01_a | 9862-12123 | 9862 | 2263 |
| zurich_city_14_a | 12124-12561 | 12124 | 439 |
| zurich_city_14_b | 12562-13137 | 12562 | 577 |
| zurich_city_14_c | 13138-14327 | 13138 | 1191 |
| zurich_city_12_a | 14328-15091 | 14328 | 765 |

## Baseline coverage constraint

Single-modality baselines were only evaluated under corruptions affecting their
own modality. This is correct (an RGB corruption cannot change an event-only
model's input), but it means:

- **5-way comparison is only possible on clean.**
- Under RGB corruptions: RGB-only degrades; Event-only is constant at its clean
  0.4438 -> draw it as a flat reference line, do not re-run it.
- Under event corruptions: Event-only degrades; RGB-only is constant at 0.6860.

## The six videos

Rendered with `scripts/render_demo_clips.py --clip all`, written to `media/demo/`.
Titles are deliberately plain: sequence, split, and the corruption's parameters.
Everything else is left for the viewer to read off the alpha bar and the
detected/ground-truth counters.

| File | Condition | Sequence | Global frames | Length |
|---|---|---|---|---|
| `clean_all_models.mp4` | clean, 2x2 of all four models | thun_02_a | 3204-3704 | 25s |
| `gamma_darkening_s2.mp4` | gamma darkening s2 | zurich_city_12_a | 14483-15047 | 28s |
| `overexposure_s2.mp4` | overexposure s2 | thun_02_a | 6475-6975 | 25s |
| `event_dropout_s2.mp4` | event dropout s2 | interlaken_01_a | 10344-10944 | 30s |
| `background_noise_s2.mp4` | background noise s2 | zurich_city_12_a | 14328-14892 | 28s |
| `gamma_darkening_severity.mp4` | clean / s1 / s2 ladder | zurich_city_15_a | 36-536 | 25s |

Measured over each window (true positives at IoU 0.5, confidence 0.25):

| Video | GT boxes | Fixed fusion | Gate |
|---|---|---|---|
| gamma_darkening_s2 | 1987 | 273 | 1159 |
| overexposure_s2 | 3786 | 2572 | 2674 |
| event_dropout_s2 | 1502 | 915 | 1068 |
| background_noise_s2 | 1524 | 1146 | 1153 |

The severity ladder shows the same 500 frames at three corruption levels; mean
alpha over the window is 0.445 clean, 0.292 at severity 1, 0.240 at severity 2.

## Learned gate - UNRESOLVED

`origin/Learned_Gate_experiment` (commit 79fa63a) has `LearnedFusionDetector`:
a 5->16->1 MLP with sigmoid, matching Tristan's spec. But:

- **No learned-gate checkpoint exists** in the results drop (every `.pt` is
  rgb / event / fusion / rule / randalpha).
- **No learned-gate eval run directory exists** (every `config.json` has
  modality rgb, event, fusion, or gated).
- Yet `Results Comparison Tables.xlsx` > `Sheet4` has learned-gate test numbers
  (mAP50 0.6831, mAP50-95 0.4784, precision 0.7585, recall 0.6375, plus a full
  corruption column). These are distinct from every run in the drop.

**Action:** ask Tristan/Will for the checkpoint + `out/eval/` dirs. Without them a
learned-gate video cannot be rendered - only the Sheet4 table can be quoted.

## Render requirements

- `brew install ffmpeg` (currently missing; hard blocker)
- `scripts/render_alpha_video.py` currently: 2-up only, and hard-rejects any
  corruption except gamma_darkening. Needs:
  - N-up columns (up to 4 models)
  - all four corruptions via `src/corruptions/modality.py:ModalityCorruptor`
  - an event-histogram panel for V3/V4
  - alpha-vs-time plot for V5
- Everything else renders on CPU from the saved CSVs - no GPU, no model loading.
