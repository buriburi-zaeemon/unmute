"""
UNMUTE End-to-End Release Validation Harness (Week 8 Sub-task 8.1).

Exercises live HTTP and WebSocket flows on dedicated port 8505 (`http://127.0.0.1:8505`):
1. Static frontend assets, Practice Studio UI IDs, 3D guides, and TTS locale hooks
2. Health & dictionary endpoints (`/api/status`, `/api/dictionary`)
3. Dual-language REST prediction, sequence normalization, session inspection & clear
4. Live WebSocket ASL/ISL config, streaming & reset (`/ws/live-stream`)
5. Bilingual video upload & subtitle export (`/api/upload-video?language=ASL|ISL`, SRT/VTT/JSON/TXT)
6. Custom gesture save/list/delete lifecycle
7. Port 8505 launcher & shutdown scripts (`run.py`, `stop.py`, `start.bat`, `start.ps1`)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import pathlib
import py_compile
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional

import cv2
import httpx
import numpy as np
from websockets.sync.client import connect as ws_connect

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from evaluation.system_metrics import DEFAULT_PORT
from evaluation.ws_benchmark import (
    _BenchmarkHandExtractor,
    _encode_sample_jpeg,
    _live_uvicorn_server,
)
from ml.evaluation.integration_benchmark import _synthetic_hand


def _validate_launchers_and_port_8505() -> Dict[str, Any]:
    root = pathlib.Path(REPO_ROOT)
    required_files = ["run.py", "stop.py", "start.bat", "start.ps1"]
    missing = [f for f in required_files if not (root / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing launcher scripts: {missing}")

    run_src = (root / "run.py").read_text(encoding="utf-8")
    stop_src = (root / "stop.py").read_text(encoding="utf-8")
    assert "UNMUTE_PORT = 8505" in run_src
    assert "UNMUTE_PORT = 8505" in stop_src
    py_compile.compile(str(root / "run.py"), doraise=True)
    py_compile.compile(str(root / "stop.py"), doraise=True)

    help_checks: Dict[str, int] = {}
    for script in ("run.py", "stop.py"):
        proc = subprocess.run(
            [sys.executable, str(root / script), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"{script} --help failed: {proc.stderr}")
        help_checks[script] = proc.returncode

    return {
        "scripts_present": required_files,
        "port_8505_configured": True,
        "cli_help_exit_codes": help_checks,
        "passed": True,
    }


def _create_temp_avi(tmp_dir: str, name: str = "release_sample.avi") -> pathlib.Path:
    vid_path = pathlib.Path(tmp_dir) / name
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (120, 120))
    for _ in range(10):
        writer.write(np.zeros((120, 120, 3), dtype=np.uint8))
    writer.release()
    return vid_path


def run_release_validation(
    port: int = DEFAULT_PORT,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute end-to-end release checks against live port 8505 and optionally write JSON report."""
    import backend.main as bm

    base_url = f"http://127.0.0.1:{port}"
    ws_url = f"ws://127.0.0.1:{port}/ws/live-stream"
    frame_bytes = _encode_sample_jpeg()
    import base64

    frame_b64 = base64.b64encode(frame_bytes).decode("ascii")
    checks: Dict[str, Any] = {}
    checks["launchers_and_port_8505"] = _validate_launchers_and_port_8505()

    orig_ext = bm.extractor
    orig_dual = bm.dual_extractor
    orig_vp_ext = bm.video_processor.extractor
    orig_vp_dual = bm.video_processor.dual_extractor
    temp_gesture_name = "__REL_VAL_TEMP__"

    uploaded_saved_paths: List[str] = []

    with _live_uvicorn_server("127.0.0.1", port):
        try:
            with httpx.Client(base_url=base_url, timeout=15.0) as client:
                # 1. Static frontend & Practice Studio / TTS hooks
                assets_ok = {}
                for path in (
                    "/",
                    "/static/app.js",
                    "/static/styles.css",
                    "/static/three.min.js",
                    "/static/OrbitControls.js",
                ):
                    r = client.get(path)
                    if r.status_code != 200:
                        raise AssertionError(f"Asset {path} returned {r.status_code}")
                    assets_ok[path] = r.status_code

                html_text = client.get("/").text
                js_text = client.get("/static/app.js").text
                assert 'id="practice-target-canvas"' in html_text
                assert "DYNAMIC_COMPOUND_GUIDES" in js_text and "openInspectorModal" in js_text
                assert "en-US" in js_text and "en-IN" in js_text and "speechSynthesis" in js_text
                checks["frontend_assets_and_ui_hooks"] = {"status_codes": assets_ok, "passed": True}

                # 2. Health & Dictionary
                st = client.get("/api/status").json()
                assert st["status"] == "online"
                assert st["supported_languages"] == ["ASL", "ISL"]
                assert st["dictionary_size"] == 47
                assert all(
                    st["ml_models_loaded"][k] is True
                    for k in ("asl_mlp", "isl_mlp", "asl_dynamic_lstm", "isl_dynamic_lstm")
                )
                dict_res = client.get("/api/dictionary").json()
                assert len(dict_res["dictionary"]) == 47
                checks["status_and_dictionary"] = {"ml_models_loaded": st["ml_models_loaded"], "dictionary_size": 47, "passed": True}

                # 3. REST Frame Inference (ASL + ISL) + Sequence NLP + Session Clear
                bm.extractor = _BenchmarkHandExtractor(num_hands=1)  # type: ignore[assignment]
                bm.dual_extractor = _BenchmarkHandExtractor(num_hands=2)  # type: ignore[assignment]

                asl_pred = client.post(
                    "/api/predict-frame",
                    json={"image_base64": frame_b64, "language": "ASL", "recognition_mode": "hybrid", "session_id": "rel_val_asl"},
                )
                assert asl_pred.status_code == 200 and asl_pred.json()["has_hands"] is True

                isl_pred = client.post(
                    "/api/predict-frame",
                    json={"image_base64": frame_b64, "language": "ISL", "recognition_mode": "hybrid", "session_id": "rel_val_isl"},
                )
                assert isl_pred.status_code == 200 and isl_pred.json()["is_bimanual"] is True

                bad_lang = client.post("/api/predict-frame", json={"image_base64": frame_b64, "language": "FR"})
                assert bad_lang.status_code == 400

                seq_asl = client.post("/api/process-sequence", json={"tokens": ["I", "GO", "HOME", "YESTERDAY"], "language": "ASL"})
                assert seq_asl.status_code == 200 and seq_asl.json()["sentence"] == "I went home yesterday."

                seq_isl = client.post("/api/process-sequence", json={"tokens": ["NAMASTE", "I", "WATER", "NEED"], "language": "ISL"})
                assert seq_isl.status_code == 200 and seq_isl.json()["sentence"] == "Namaste, I will need water."

                clr = client.post("/api/sequence/clear", json={"session_id": "rel_val_asl"})
                assert clr.status_code == 200 and clr.json()["sequence_tokens"] == []
                checks["rest_inference_and_nlp"] = {
                    "asl_sentence": seq_asl.json()["sentence"],
                    "isl_sentence": seq_isl.json()["sentence"],
                    "isl_bimanual_verified": True,
                    "passed": True,
                }

                # 4. Live WebSocket ASL + ISL + clear_sequence
                with ws_connect(ws_url, open_timeout=10, close_timeout=5) as ws:
                    ws.send(json.dumps({"type": "config", "language": "ASL", "recognition_mode": "hybrid"}))
                    assert json.loads(ws.recv())["language"] == "ASL"
                    ws.send(frame_bytes)
                    assert json.loads(ws.recv())["has_hands"] is True

                    ws.send(json.dumps({"type": "config", "language": "ISL", "recognition_mode": "hybrid"}))
                    assert json.loads(ws.recv())["language"] == "ISL"
                    ws.send(frame_bytes)
                    assert json.loads(ws.recv())["is_bimanual"] is True

                    ws.send(json.dumps({"type": "clear_sequence"}))
                    assert json.loads(ws.recv())["type"] == "sequence_cleared"
                checks["websocket_live_stream"] = {"ws_url": ws_url, "passed": True}

                # 5. Bilingual Video Upload & Subtitle Export (ASL + ISL)
                mock_ext_1 = _BenchmarkHandExtractor(num_hands=1)
                mock_ext_2 = _BenchmarkHandExtractor(num_hands=2)
                bm.video_processor.extractor = mock_ext_1  # type: ignore[assignment]
                bm.video_processor.dual_extractor = mock_ext_2  # type: ignore[assignment]

                video_jobs_summary: Dict[str, Any] = {}
                with tempfile.TemporaryDirectory() as tmp_dir:
                    sample_avi = _create_temp_avi(tmp_dir)
                    avi_bytes = sample_avi.read_bytes()

                    for lang in ("ASL", "ISL"):
                        up = client.post(
                            f"/api/upload-video?language={lang}",
                            files={"file": (f"rel_{lang}.avi", avi_bytes, "video/avi")},
                        )
                        assert up.status_code == 200, up.text
                        job_id = up.json()["job_id"]
                        with bm.video_jobs_lock:
                            sp = bm.video_jobs.get(job_id, {}).get("saved_path")
                            if sp:
                                uploaded_saved_paths.append(sp)

                        final_status = None
                        for _ in range(80):
                            st_res = client.get(f"/api/video-status/{job_id}").json()
                            final_status = st_res["status"]
                            if final_status in ("completed", "failed"):
                                break
                            time.sleep(0.05)
                        assert final_status == "completed"

                        result_res = client.get(f"/api/video-result/{job_id}")
                        assert result_res.status_code == 200 and result_res.json()["language"] == lang
                        for fmt in ("srt", "vtt", "json", "txt"):
                            sub_res = client.get(f"/api/export-subtitles/{job_id}?format={fmt}")
                            assert sub_res.status_code == 200
                        video_jobs_summary[lang] = {"job_id": job_id, "formats_verified": ["srt", "vtt", "json", "txt"]}

                checks["video_upload_and_subtitles"] = {"languages": video_jobs_summary, "passed": True}

                # 6. Custom Gesture CRUD Lifecycle
                sample_lm = _synthetic_hand()
                save_res = client.post(
                    "/api/custom-gesture/save",
                    json={"gesture_name": temp_gesture_name, "landmarks_batch": [sample_lm, sample_lm]},
                )
                assert save_res.status_code == 200
                lst = client.get("/api/custom-gesture/list").json()["gestures"]
                assert any(
                    (item.get("name") if isinstance(item, dict) else item) == temp_gesture_name
                    for item in lst
                )
                del_res = client.delete(f"/api/custom-gesture/{temp_gesture_name}")
                assert del_res.status_code == 200
                checks["custom_gesture_crud"] = {"passed": True}
        finally:
            bm.extractor = orig_ext
            bm.dual_extractor = orig_dual
            bm.video_processor.extractor = orig_vp_ext
            bm.video_processor.dual_extractor = orig_vp_dual
            try:
                bm.gesture_trainer.delete_gesture(temp_gesture_name)
            except Exception:
                pass
            for sp in uploaded_saved_paths:
                try:
                    if os.path.exists(sp):
                        os.remove(sp)
                except OSError:
                    pass

    report = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "base_url": base_url,
            "ws_url": ws_url,
            "port": port,
        },
        "checks": checks,
        "manual_qa_remaining": (
            "Automated validation uses live port 8505 HTTP/WS transport with deterministic hand landmarks "
            "and synthetic video clips. Interactive browser webcam capture & speaker audio output require manual QA."
        ),
        "all_passed": all(bool(item.get("passed")) for item in checks.values()),
    }
    if output_path:
        out = pathlib.Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="UNMUTE Release Validation Harness (Sub-task 8.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--output", type=str, default="reports/release_validation_report.json")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    res = run_release_validation(port=args.port, output_path=args.output)
    print(f"Release validation -> {args.output} | all_passed={res['all_passed']} | checks={len(res['checks'])}")
