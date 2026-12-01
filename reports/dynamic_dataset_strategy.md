# UNMUTE — Dynamic Sign Language Dataset Strategy & Sequence Spec (Track A Starter Slice)

**Owner (Contributor 2 — Track A, 50% Share):** Contributor 1 (`Pranav Akshit`)  
**Branch:** `contributor-2-dynamic-nlp`  
**Covered Weeks / Sub-Tasks:** Week 1 (`1.3`, `1.4`, `1.5`), Week 2 (`2.1–2.5`), Week 3 (`Self-Phalange Dynamic Normalization`)  
**Track B Status:** Left completely untouched & reserved strictly for Contributor 3 (`AnanyaRana2312`)  

---

## 1. Controlled Dynamic Vocabulary (`ml/data/labels.py`)

Both ASL and ISL are supported concurrently:

| Language Mode | Feature Dim (`D`) | Dynamic Classes (`7` ASL / `7` ISL) | Why Temporal Modelling Is Required |
| :--- | :---: | :--- | :--- |
| **ASL** (Unimanual) | `109` | `HELLO`, `THANK YOU`, `YES`, `NO`, `PLEASE`, `J`, `Z` | Handshape alone collides with static signs (`HELLO` vs `STOP`/`5`, `YES` vs fist `A`/`S`/`T`, `I` vs traced `J`, `1` vs traced `Z`). Trajectory over time disambiguates motion. |
| **ISL** (Bimanual / Dual-Hand) | `228` | `HELLO`, `THANK YOU`, `YES`, `NO`, `PLEASE`, `HELP`, `WATER` | Signs such as `HELP` involve coordinated two-hand upward lifting and relative inter-hand motion trajectories encoded in the `228`-dim dual-hand vector (`109` primary + `109` secondary + `10` inter-hand spatial metrics). |

---

## 2. Temporal Tensor Representation (`(B, T, D)`)

- **Fixed Sequence Length:** $T = 30$ frames per clip (~1.0s–1.2s at 25–30 FPS). Shorter clips are linearly interpolated across time (`T > 0`) or zero-padded to $T=30$; empty detections return a zero-filled `(30, D)` sequence flagged with `detected_frames=0`.
- **Self-Phalange Invariant Frame Features:** Per-frame extraction strictly reuses `FeatureEngineer.extract_features` (`109`-dim ASL) and `FeatureEngineer.extract_dual_features` (`228`-dim ISL). Bounding-box pixel scaling is explicitly prohibited so dynamic features remain invariant across camera distances and hand proportions.

---

## 3. Public Video Dataset Survey & Verified Open Metadata Counts

Live check against public open-access [`dxli94/WLASL`](https://github.com/dxli94/WLASL) metadata index (`WLASL_v0.3.json`, 2,000 glosses) on `2026-11-12`:
- Observed instance counts for target dynamic glosses in `WLASL_v0.3.json`:
  - `help`: **22** video instances
  - `no`: **22** video instances
  - `yes`: **22** video instances
  - `water`: **18** video instances
  - `please`: **15** video instances
  - `thank you`: **14** video instances
  - `hello`: **13** video instances
  - `j`: **7** video instances
  - `z`: **0** instances in `WLASL_v0.3.json` (requires supplemental ASL alphabet motion video capture or secondary public ASL-motion clip collection).
- **ISL Dynamic Corpus:** [`AI4Bharat/INCLUDE`](https://huggingface.co/datasets/ai4bharat/INCLUDE) (`4,200+` isolated ISL videos across `263` classes) provides real multi-signer ISL video coverage for overlapping dynamic glosses (`HELLO`, `THANK YOU`, `YES`, `NO`, `PLEASE`, `HELP`, `WATER`).

---

## 4. Zero-Leakage Video-Level Split Strategy

`split_sequences_by_video_id()` enforces strict **video-ID grouping** before assigning `70%` train / `15%` validation / `15%` test partitions:
- Frames or sliding windows extracted from the same `video_id` are never distributed across different splits.
- Stratified class allocation balances rare classes (`j`: 7 instances) across splits whenever sufficient distinct `video_id`s exist.
- Because full external WLASL/INCLUDE raw video archives and signer-independent webcam captures have not yet been downloaded and trained into LSTM `.pt` checkpoints in this starter slice, **zero model accuracy metrics are claimed or fabricated** at this stage.

