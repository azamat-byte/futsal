# Full Speaker Script & Course Project Q&A Guide

**Presentation Title:** AI Futsal Analysis — Single-Camera Tactical Intelligence Pipeline  
**Course & University:** Adam Mickiewicz University · Artificial Intelligence (2026)  
**Author:** Azamat  
**PowerPoint Deck:** [`presentation_pack/AI_Futsal_Analysis_AMU.pptx`](../presentation_pack/AI_Futsal_Analysis_AMU.pptx) (mirrored at [`presentation/AI_Futsal_Analysis_AMU.pptx`](../presentation/AI_Futsal_Analysis_AMU.pptx)) — **16 Slides** (`20.0 × 11.25 in`, Blue & Yellow Modern template) with **4 natively embedded playable H.264 MP4 videos** + embedded slide speaker notes  
**Target Duration:** ~15 Minutes Presentation + 5 Minutes Professor & Class Q&A  

---

## Part 1: Timing, Pacing & Embedded PowerPoint Video Cues

| Presentation Block | Slides | Target Time | Cumulative | Key Delivery Focus |
| :--- | :---: | :---: | :---: | :--- |
| **1. Problem & Indoor Futsal Challenges** | 1–3 | 2 min 45 s | 02:45 | Introduce the project, why coaches lack indoor analytics, and 5 reasons futsal CV is hard (including missing static-camera & court-keypoint datasets). |
| **2. AI Model Stack & Roboflow Datasets** | 4–6 | 3 min 35 s | 06:20 | Present the 4 core models and **why** each was chosen, backed by live Roboflow stats for `new_futsal` (974 imgs, **11,326 boxes incl. 2,153 `numbers`**) & `keypoints-ovj9c` (415 imgs, 11 versions). |
| **3. Pipeline, Scene Gating & Two-Stage OCR** | 7–10 | 4 min 30 s | 10:50 | Walk through the 6-phase architecture, Broadcast Scene Gating (`410` paused frames), two-stage `numbers` + IoS matching, and the local 4-bit `Qwen2.5-VL-3B` upgrade. |
| **4. Live Embedded Video Demos & Benchmarks** | 11–14 | 3 min 50 s | 14:40 | Play all 4 embedded H.264 MP4 demos directly inside PowerPoint (`KAZ vs LBY` 9/9 = 100% + `BRA vs ARG 60s` 50.5% labeled + 2D radar), summarize metrics & 4 charts. |
| **5. Conclusions, Roadmap & Q&A** | 15–16 | 1 min 00 s | 15:40 | State achievements, honest limitations, 4-step engineering roadmap, and open for questions. |

### Embedded PowerPoint Video Checklist (Click Directly in Slide Show Mode — Works 100% Offline)
- **Slide 11 (`Demo 1: KAZ vs LBY`)**:
  - **Left video (`01_kaz_vs_lby_1126_broadcast.mp4`, 10s)**: Click to play — point out **9/9 legible jerseys (100%, 0 errors)** — **ALL 5/5 Kazakhstan players on court** (`#2, #5, #8, #9, #14`, including tiny chest `#14` on the far touchline) plus Libya `#3, #4, #5, #8`, live **`PASS: #14 -> #2 (KAZ)`** and **`PASS: #8 -> #14 (KAZ)`**, and the 2D Voronoi radar.
  - **Right video (`02_kaz_vs_lby_11266_broadcast.mp4`, 8.2s)**: Click to play — highlight **6 resolved players** (including newly recovered front-chest `KAZ #3` and `LBY #2`, plus `KAZ #14`, `LBY #4, #12`), **4 passes**, and `71.9%` KAZ pitch control.
- **Slide 12 (`Demo 2: BRA vs ARG (60s)`)**:
  - **Left video (`03_bra_vs_arg_1112_60s_broadcast.mp4`, 60s)**: Click to play — narrate the 4 timestamps on the right (`00.0–34.7s` 6/6 exact jerseys `BRA #4, #6, #7, #13` & striped `ARG #13, #14` -> `34.7–48.3s` `TRACKING PAUSED` across 410 close-up/replay frames -> `48.3s` clean resume with **3 players stitched across the cut**: `BRA #7` 1,384f, `ARG #13` 1,384f, `BRA #4` 651f -> `59.0s` confirmed `22.2 m/s` / `80 km/h` shot credited automatically to **`BRA #7`**!).
  - **Right-top video (`03_bra_vs_arg_1112_60s_radar.mp4`, 60s)**: Click to show the synchronized standalone 2D `40×20m` Voronoi radar with `Control BRA / ARG` header.

---

## Part 2: Word-for-Word Speaker Script (Slides 1–16)

### Slide 1 — AI Futsal Analysis (`00:00 – 00:40`)
"Good morning/afternoon everyone! For our **Artificial Intelligence** course at **Adam Mickiewicz University**, I built an end-to-end **AI Futsal Analysis** system.

The core question behind this project is simple but demanding: given only a single, uncalibrated 1080p TV broadcast video of a futsal match, can an AI pipeline automatically reconstruct 40-by-20-meter metric player trajectories, Voronoi pitch control, pass and shot maps, and persistent jersey numbers — running locally on a consumer 4-gigabyte laptop GPU? Over the next 15 minutes, I'll walk through the futsal CV challenges, my custom Roboflow datasets and model-selection experiments, the six-phase system architecture, and live embedded video demos from the FIFA Futsal World Cup."

---

### Slide 2 — Project Overview (`00:40 – 01:40`)
"Elite futsal is high-speed 5-versus-5 tactical chess on a compact 40-by-20-meter court. Yet coaches still rely heavily on manual video tagging because indoor arenas block GPS signals, wearables are banned in official matches, and multi-camera stadium tracking rigs are prohibitively expensive.

My system solves this from **one broadcast camera** by combining four AI building blocks: a custom-trained 4-class **Roboflow RF-DETR** detector (players, goalkeepers, ball, **and dedicated jersey number boxes**), a custom 26-keypoint court model, an automatic **Broadcast Scene Gate** that pauses on close-ups and replays, and a locally quantized **4-bit Qwen2.5-VL-3B** Vision-Language Model for jersey number recognition using just **2.54 GB of VRAM**."

---

### Slide 3 — Why Futsal Breaks CV (`01:40 – 02:45`)
"Why couldn't we just reuse an off-the-shelf outdoor 11-a-side football tracker? Five indoor and data challenges break standard football computer vision immediately:

1. **Extreme Player Density:** 10 players and 2 referees share just 800 square meters — roughly 9× denser than outdoor football — causing constant occlusions and tracker ID switches.
2. **Unlimited Flying Substitutions:** Players run on and off continuously along touchlines without stopping play, fragmenting tracks and leaking warming-up bench players into active stats.
3. **Small, Fast, Sole-Trapped Ball:** A smaller, low-bounce ball constantly disappears under players' boots or blurs at 80+ km/h.
4. **Indoor Visual Artifacts:** Bright arena floor glare, overlapping basketball or handball lines, and wildly varying court surfaces — blue tournament floors, wood parquet, and black arenas, shown on the left.
5. **No Static-Camera or Court-Keypoint Datasets:** On top of those visual hurdles, I could not find a good public futsal dataset recorded from a single static camera, nor could I find an existing futsal court-keypoint dataset — so I sourced TV broadcast match videos to build my own detection dataset (`new_futsal`) and annotated a custom 26-landmark court keypoint dataset (`keypoints-ovj9c`) from scratch."

---

### Slide 4 — Core AI Model Stack (`02:45 – 04:00`)
"Instead of relying on a single black-box model, I engineered a four-model stack where every component was chosen through direct experiments:

1. **Detection — RF-DETR Small (4 Classes)** (`new_futsal-z76hb`, 974 images, **11,326 boxes**, `91.2% mAP@50`, `93.1%` precision): An end-to-end NMS-free transformer that detects players, goalkeepers, the ball, **and 2,153 tiny jersey number boxes in ONE single pass**, feeding clean digit crops straight into OCR.
2. **26-Keypoint Court — RF-DETR Two-Stage** (`keypoints-ovj9c v11`, 415 images, `100.0% mAP@50`, `100%` precision): Beat both `YOLOv8x-pose` (`99.5%`) and the 1-stage preview (`0%`), giving clean 26-point RANSAC homographies on oblique camera pans.
3. **Jersey OCR — Two-Stage `IoS >= 0.80` + 4-bit `Qwen2.5-VL-3B`** (`2.54 GB VRAM` locally): Stage-1 number crops strip kit stripes and sponsor logos; dynamic-resolution ViT reads low-contrast green-on-yellow Brazil shirts (`#4, #6, #7, #13`) and striped Argentina kits (`#13, #14`) — hitting **9/9 = 100%** on `1126.mp4`.
4. **Tracking & Re-ID — ByteTrack + CIELAB K-Means + SigLIP + Hungarian**: Unsupervised court-masked CIELAB clustering separates any kit automatically, and iterative conflict-aware Hungarian assignment guarantees zero simultaneous teammate ID collisions while stitching **3 players across the 13.7s camera cut**."

---

### Slide 5 — Dataset 1: `new_futsal` (`04:00 – 05:10`)
"Let's look closely at the two custom datasets I built and trained in **Roboflow**.

First is **`new_futsal`** for object detection. It evolved across three iterations shown on the bottom-left chart:
- **v1 (`RF-DETR Large`, 520 images, 3 classes):** `96.0% mAP@50`.
- **v2 (`RF-DETR Medium`, 974 images, 3 classes):** `93.6% mAP@50`, `96.4%` precision across harder multi-arena clips.
- **v3 Deployed (`RF-DETR Small + numbers`, 974 images, `682/195/97` split, 4 classes):** I annotated **2,153 dedicated jersey `numbers` bounding boxes**, bringing the dataset to **11,326 total boxes** (`7,506` players, `2,153` numbers, `844` goalkeepers, `823` balls).

Even though tiny `18×27`-pixel jersey digits are naturally harder to detect (`91.21% mAP@50`, `93.10%` precision), look at the top-right live frame — those green `numbers` boxes lock directly onto `KAZ #8` and `LBY #4`, boosting downstream jersey recognition from **7/7 → 9/9** on `1126.mp4` and boosting World Cup Final labeled track-frames by **+40%** (`36.0% → 50.5%`)!"

---

### Slide 6 — Dataset 2: `keypoints-ovj9c` (`05:10 – 06:20`)
"Second is **`keypoints-ovj9c`**, my custom **26-keypoint FIFA futsal court landmark dataset** — illustrated on the top-right 2D 40×20m court schema showing all 26 color-coded landmarks (`0–25`: corners & halfway, goal posts, center circle, and 6m/10m penalty arcs & marks).

On the top-left graph you can see how I iterated across **11 dataset versions** — growing from 267 images in v7, auditing and fixing keypoint ID ordering in v8 (`350` images), through v9–10 (`391`), up to **415 annotated images** (`349 train / 33 valid / 33 test`, **861 pitch instances**) in v11.

More importantly, look at the bottom-left model benchmark: the early **v2 RF-DETR 1-stage keypoint preview** failed (`0% mAP@50`), **`YOLOv8x-pose`** reached **`99.5% mAP@50`** (`99.84%` precision), and our deployed **`RF-DETR Keypoint Two-Stage`** model achieved **`100.0% mAP@50`, `100.0%` precision, and `100.0%` recall**, giving rock-solid 40×20m RANSAC homographies."

---

### Slide 7 — System Pipeline (`06:20 – 07:30`)
"All models run inside one modular, resumable Python package (`src/futsal/`) organized into three clean stages (six phases total):

1. **Perception & Scene Gating (Phases 1–2):** Single-pass 4-class RF-DETR detection (caching both `balls.csv` and `numbers.csv` so neither Phase 4 nor Phase 6 ever re-runs detection), ByteTrack tracking, court-masked CIELAB K-Means team assignment, pre-detection close-up pause gating, and cut-aware 26-keypoint RANSAC homography with Lucas-Kanade optical flow between keyframes.
2. **Tactical & Event Engine (Phases 3–4):** Rolling-median position and velocity smoothing (capped at physical 36 km/h futsal limits), Voronoi pitch control, team convex-hull compactness, interpolated ball possession, passes, and `>= 3.0 m/s` confirmed shots.
3. **Identity & Broadcast Export (Phases 5–6):** Two-stage `numbers.csv` + IoS matching, 4-bit `Qwen2.5-VL` logit-gated OCR, conflict-aware Hungarian Re-ID, and final H.264 broadcast video, standalone 2D radar, SQLite telemetry database, and 4 tactical charts."

---

### Slide 8 — Broadcast Scene Gating (`07:30 – 08:40`)
"A huge failure mode in broadcast sports AI is non-tactical footage: TV directors constantly cut to coaches on the bench, zoomed celebrations, and slow-motion replays. Running a detector on a coach's face corrupts heatmaps and wastes compute.

Our **`BroadcastSceneManager`** solves this *before* neural detection runs. It calibrates a lightweight 2-zone spatial HSV color signature of the wide broadcast camera (upper arena/crowd band vs. lower court band) and pairs it with a bounding-box height zoom guard. On our 60-second Brazil vs. Argentina Final clip (`1112.mp4`), it caught and skipped all **410 close-up and replay frames** (frames 1041–1450) with **zero RF-DETR calls**, displayed a clean `TRACKING PAUSED` indicator as shown on the right, and reset ByteTrack cleanly the moment wide coverage resumed at 48.3 seconds."

---

### Slide 9 — Jersey OCR & Re-ID (`08:40 – 09:50`)
"Reading tiny, motion-blurred futsal jersey numbers from whole player torsos is notoriously noisy. Inspired by Roboflow's two-stage sports pipeline, our **`TrackJerseyResolver`** solves this in three layers:

1. **Two-Stage RF-DETR + IoS Harvesting:** Stage-1 tight jersey number boxes (`numbers.csv`) are matched to tracked players via **Intersection over Smaller Area (`IoS >= 0.80`)** — automatically rejecting ambiguous overlapping collisions — padded and upscaled for OCR, with sharp torso and shorts crops kept as graceful fallback.
2. **Zero-Latency Softmax Gating + FIFA Squad Bounds:** While `Qwen2.5-VL` decodes digits greedily (`output_scores=True`), we read its digit-token probabilities directly and enforce FIFA's `1–14` futsal squad range — abstaining cleanly on blurry shirts instead of hallucinating.
3. **Iterative Conflict-Aware Hungarian 1-to-1:** Simultaneous teammates can *never* receive the same number, while temporally disjoint track fragments stitch cleanly into one identity via jersey `#` and SigLIP embeddings — achieving **9/9 = 100%** on `1126.mp4`."

---

### Slide 10 — SmolVLM vs Qwen2.5-VL (`09:50 – 10:50`)
"Here is a direct before-and-after ablation on the exact same World Cup Final frame (frame 520 of `1112.mp4`).

On the left, our initial **`SmolVLM-500M` whole-torso + CLAHE** pipeline misread Brazil's low-contrast green-on-yellow `#7` as `#2` and missed Brazil `#13`, Argentina `#13`, and Argentina `#14` (`PASS: ID2 -> ID10`).

On the right, adding our **Stage-1 RF-DETR `numbers` detector + IoS matching + local 4-bit `Qwen2.5-VL-3B`** (still just **2.54 GB VRAM** on my GTX 1650 Ti) fixed `BRA #7` and `BRA #13`, recovered `BRA #6` and striped `ARG #14`, lifted World Cup labeled track-frames from **36.0% to 50.5% (+40.3% relative jump)**, stitched **three players (`BRA #7`, `ARG #13`, `BRA #4`) across the camera cut**, and upgraded the live event banner to **`PASS: #13 -> #14 (ARG)`**!"

---

### Slide 11 — Demo 1: KAZ vs LBY (`10:50 – 11:55`)
> **[CLICK LEFT VIDEO, THEN RIGHT VIDEO IN POWERPOINT]**

"Now let's watch the actual pipeline output live right here inside PowerPoint!

First, on **`1126.mp4`** (left, 10 seconds): our two-stage RF-DETR `numbers` detector harvested **1,549 tight number boxes** across 300 frames, resolving **9 out of 9 legible players with 100% accuracy and 0 errors** — including **ALL 5 of 5 Kazakhstan players on court** (`#2, #5, #8, #9`, plus newly recovered tiny far-touchline chest `#14`!) and Libya `#3, #4, #5, #8`. Watch the live pass pills confirm **`PASS: #14 -> #2 (KAZ)`** and **`PASS: #8 -> #14 (KAZ)`** right alongside the 2D Voronoi radar!

Second, on **`11266.mp4`** (right, 8.2 seconds): **945 Stage-1 number boxes** unlocked tiny front-chest reads (`KAZ #3` and `LBY #2`) alongside `KAZ #14` and `LBY #4/#12`, with **4 passes** and `71.9%` Kazakhstan pitch control."

---

### Slide 12 — Demo 2: BRA vs ARG (60s) (`11:55 – 13:10`)
> **[CLICK LEFT 60s BROADCAST VIDEO, THEN RIGHT 2D RADAR VIDEO]**

"Next is our 60-second stress test from the FIFA Futsal World Cup Final: Brazil vs. Argentina (`1112.mp4`), alongside its synchronized standalone 2D Voronoi radar on the top-right. Watch four automated behaviors unfold with zero manual intervention:

1. **`00.0 – 34.7s`:** Live wide tracking of **6/6 exact jerseys** — `BRA #4, #6, #7, #13` and striped `ARG #13, #14` (**50.5%** of all track-frames continuously labeled!).
2. **`34.7 – 48.3s`:** Broadcast cuts to bench close-ups and replays — `TRACKING PAUSED` triggers instantly across all **410 frames** with zero spurious detections.
3. **`48.3 – 60.0s`:** Wide view returns cleanly, and **three players stitch seamlessly across the cut**: `BRA #7` (`1,384f`), `ARG #13` (`1,384f`), and `BRA #4` (`651f`).
4. **`59.0s`:** A velocity-confirmed **22.2 m/s (80 km/h)** strike into the left goal mouth is logged automatically — and thanks to cross-cut stitching, credited directly to **`BRA #7` (Dyego)**!"

---

### Slide 13 — Evaluation Results (`13:10 – 13:55`)
"This table brings together all our verified Roboflow training benchmarks and live two-stage broadcast evaluations in one view:

- **`new_futsal` (`RF-DETR Small`, 4 classes):** 974 images, **11,326 boxes** (incl. **2,153 `numbers`**) → **91.21% mAP@50**, **93.1% precision**.
- **`keypoints-ovj9c` (`RF-DETR Two-Stage`):** 415 images, 11 versions → **100.0% mAP@50**, **100% recall** (beating `YOLOv8x-pose`'s 99.5%).
- **`1126.mp4`:** **9/9 legible jerseys (100% — ALL 5/5 KAZ!)**, 3 passes, 0 errors.
- **`11266.mp4`:** **6 jerseys resolved**, 4 passes, **71.9% KAZ control** (`945` number boxes).
- **`1112.mp4`:** **50.5% labeled track-frames**, **6/6 exact jerseys**, **410 paused frames**, 15 passes, **`BRA #7` 80 km/h shot**, **2.54 GB peak VRAM**, and **71/71 passing pytest tests**."

---

### Slide 14 — Tactical Analytics (40×20m) (`13:55 – 14:40`)
"Every run also writes a structured SQLite database (`telemetry.db`) and automatically generates four coaching-ready 40×20m tactical charts:

- **Top-Left (`Pass & Shot Map`):** Merges track fragments by confirmed jersey `#`, plotting all 15 passes and the golden star for Brazil `#7`'s 80 km/h shot.
- **Top-Right (`Court Occupancy Heatmaps`):** Compares Brazil's attacking weight against Argentina's defensive shape.
- **Bottom-Left (`Voronoi Pitch Control & Spacing Timeline`):** Notice the clean empty gap from `34.7s` to `48.3s` — visual proof that Broadcast Scene Gating kept close-up noise completely out of our match timeline.
- **Bottom-Right (`Player Physical Dashboard`):** Distance covered and sprint speeds per player — showing `ARG #13` (`83.8 m`), `BRA #7` (`67.3 m`), `BRA #13` (`41.8 m`), and `ARG #14` (`39.2 m`) tracked continuously."

---

### Slide 15 — Conclusions & Roadmap (`14:40 – 15:20`)
"To conclude, we demonstrated that single-camera 40×20m futsal analytics — including two-stage RF-DETR jersey number detection, IoS matching, and 4-bit Qwen2.5-VL OCR — can run locally on a 4 GB laptop GPU (`2.54 GB` peak VRAM, **71/71 tests passing**) with **9/9 = 100%** accuracy on `1126.mp4` and **50.5%** continuous jersey coverage (`6/6` exact) on the 60-second World Cup Final.

We are also transparent about two current limits: distant blurred stripes still challenge zero-shot VLM OCR (so our confidence gate abstains instead of guessing), and rapid broadcast pans can still split pure-IoU ByteTrack trajectories. Our four-step roadmap tackles both directly: (1) fine-tune a compact **SmolVLM2 or PARSeq** model on our tight futsal number crops for ~20× faster OCR, (2) upgrade to **camera-motion BoT-SORT + OSNet Re-ID**, (3) harvest zoomed jersey reads during paused close-up replays without polluting live stats, and (4) **TensorRT / ONNX** export for real-time courtside deployment."

---

### Slide 16 — Thank You (`15:20 – 15:40`)
"Thank you for your attention! All code, documentation, and 71 automated tests are on GitHub at `github.com/azamat-byte/futsal`. I'd be happy to answer any questions about the Roboflow datasets, two-stage `numbers` detection, model selection, scene gating, or local 4-bit VLM OCR!"

---

## Part 3: Likely AI Course Q&A & Crisp Answers

### Q1: Why did you add a `numbers` class to `new_futsal` even though overall mAP@50 went from 93.6% (v2 Medium) to 91.2% (v3 Small)?
> **Answer:** "Because mAP@50 averages equally across all classes, adding 2,153 tiny `18×27`-pixel jersey number boxes naturally lowers the raw average mAP slightly — while delivering a **massive downstream system gain**. Detecting tight number boxes in the same single RF-DETR pass strips out vertical stripes and sponsor clutter, lifting `1126.mp4` from **7/7 → 9/9** (all 5/5 Kazakhstan players identified!) and lifting 60-second World Cup Final labeled track-frames by **+40%** (`36.0% → 50.5%`), including striped `ARG #14` and cross-cut `BRA #7`."

### Q2: How do you match tiny `numbers` boxes to the right player when players overlap?
> **Answer:** "Standard IoU fails because a tiny `18×27` number box inside a `70×150` player box has tiny IoU (~0.04). Instead, inspired by Roboflow's sports pipeline, we compute **Intersection over Smaller Area (`IoS = inter / min(area_num, area_player)`)** requiring `IoS >= 0.80` — AND we explicitly reject ambiguous ties where a second overlapping player also contains `>= 60%` of that same number box, preventing cross-player contamination during scrums."

### Q3: Why did RF-DETR Two-Stage beat YOLOv8x-pose and the 1-stage preview on `keypoints-ovj9c`?
> **Answer:** "We tested all three directly in Roboflow on `keypoints-ovj9c` (415 images, 26 FIFA court landmarks, 11 iterative versions). The early 1-stage RF-DETR keypoint preview failed (`0% mAP@50`). `YOLOv8x-pose` reached `99.5% mAP@50`, while Two-Stage RF-DETR first localizes the court region cleanly and then predicts all 26 landmarks inside it — achieving **`100.0% mAP@50`, `100%` precision, and `100%` recall** with cleaner RANSAC homographies on oblique camera angles."

### Q4: How do you stop the VLM from hallucinating jersey numbers on blank or blurry shirts?
> **Answer:** "Four safeguards work together: (1) Stage-1 `numbers` detection only crops visible digit regions; (2) a digit-free abstention prompt; (3) **zero-latency digit-token softmax gating** (`output_scores=True`, calibrated at `0.33` for `Qwen2.5-VL-3B`) plus FIFA's legal `1–14` futsal squad range; and (4) multi-crop quality-weighted voting solved globally via **Iterative Conflict-Aware Hungarian 1-to-1** assignment."

### Q5: Why Iterative Conflict-Aware Hungarian instead of standard 1-to-1 Hungarian?
> **Answer:** "Standard 1-to-1 assignment across an entire 60-second segment forbids *any* two tracks on the same team from sharing a jersey number — which stops two non-overlapping ByteTrack fragments of the same player from merging. Our iterative solver builds a temporal overlap conflict graph: simultaneous tracks (`>= 2` shared frames) can never share a number, while temporally disjoint fragments stitch cleanly across camera cuts — stitching **`BRA #7` (`1,384f`), `ARG #13` (`1,384f`), and `BRA #4` (`651f`)** across the 13.7-second close-up cut."

### Q6: How does Broadcast Scene Gating avoid calling RF-DETR on close-ups and replays?
> **Answer:** "`BroadcastSceneManager` learns a 2-zone spatial HSV color histogram (top 25% arena/crowd band vs. lower 75% court band) from the opening wide frames. Every incoming frame passes a fast OpenCV chi-square pre-check (plus a bounding-box height zoom guard) *before* invoking RF-DETR. On `1112.mp4`, this skipped all 410 close-up/replay frames with zero wasted neural calls."

### Q7: How did you fit a 3-billion-parameter Vision-Language Model on a 4 GB laptop GPU?
> **Answer:** "We quantized `Qwen2.5-VL-3B-Instruct` to **4-bit NF4** via `bitsandbytes`, capped the dynamic ViT token budget (`max_pixels = 196×28×28`), replaced CLAHE with clean bicubic upscaling so thin strokes on green-on-yellow Brazil shirts didn't halo, and explicitly flush CUDA caches between phases — keeping peak VRAM at **2.54 GB** on an NVIDIA GTX 1650 Ti."
