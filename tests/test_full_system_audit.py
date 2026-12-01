"""Exhaustive 10-domain full-system audit test suite for UNMUTE."""

import ast
import base64
import builtins
import json
import os
import pathlib
import py_compile
import re
import shutil
import subprocess
import symtable
import sys
import time
from typing import Dict, List

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _tracked_python_files() -> List[pathlib.Path]:
    """Return project Python source files subject to static integrity checks."""
    files = list(REPO_ROOT.glob("*.py"))
    for folder in ("backend", "sign_engine", "ml", "nlp", "tests"):
        folder_path = REPO_ROOT / folder
        if folder_path.exists():
            files.extend(folder_path.rglob("*.py"))
    return sorted(set(files))


def _collect_symtable_undefined_globals(path: pathlib.Path) -> List[str]:
    """Detect free global names in a module that are neither defined nor builtins."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, str(path))
    table = symtable.symtable(source, str(path), "exec")

    module_defs = set()
    for sym in table.get_symbols():
        if sym.is_assigned() or sym.is_imported() or sym.is_parameter() or sym.is_global():
            module_defs.add(sym.get_name())
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            module_defs.add(node.name)

    builtin_names = set(dir(builtins))
    dunders = {"__name__", "__file__", "__doc__", "__package__", "__builtins__", "__all__"}

    undefined: List[str] = []

    def _walk(st: symtable.SymbolTable) -> None:
        if st.get_type() in ("function", "class"):
            for sym in st.get_symbols():
                name = sym.get_name()
                if sym.is_free() and not sym.is_global():
                    # Ignore class-method annotations or comprehension internals cleanly
                    continue
                if sym.is_global() and not sym.is_declared_global():
                    if name not in module_defs and name not in builtin_names and name not in dunders:
                        undefined.append(f"{st.get_name()}:{name}")
        for child in st.get_children():
            _walk(child)

    _walk(table)
    return undefined


def _make_base_landmarks(offset_x: float = 0.5, offset_y: float = 0.5, scale: float = 0.12) -> List[tuple]:
    """Generate a plausible 21-point upright open palm landmark skeleton."""
    wrist = np.array([offset_x, offset_y, 0.0], dtype=np.float32)
    pts = [tuple(wrist)]
    # Thumb (1..4)
    pts.extend([
        (offset_x - 0.35 * scale, offset_y - 0.15 * scale, 0.0),
        (offset_x - 0.55 * scale, offset_y - 0.30 * scale, 0.0),
        (offset_x - 0.70 * scale, offset_y - 0.45 * scale, 0.0),
        (offset_x - 0.85 * scale, offset_y - 0.60 * scale, 0.0),
    ])
    # Index, Middle, Ring, Pinky (each 4 joints upward)
    for finger_idx, x_rel in enumerate([-0.32, -0.10, 0.12, 0.34], start=1):
        base_x = offset_x + x_rel * scale
        for joint in range(1, 5):
            y_pos = offset_y - (0.35 + joint * 0.22) * scale
            pts.append((float(base_x), float(y_pos), 0.0))
    return pts


# ---------------------------------------------------------------------------
# 1. Static Code & Symbol Integrity (*.py)
# ---------------------------------------------------------------------------
def test_audit_01_python_syntax_compile_and_undefined_globals():
    py_files = _tracked_python_files()
    assert len(py_files) >= 20
    for path in py_files:
        source = path.read_text(encoding="utf-8")
        ast.parse(source, filename=str(path))
        py_compile.compile(str(path), doraise=True)
        undefined = _collect_symtable_undefined_globals(path)
        assert not undefined, f"Undefined globals in {path.relative_to(REPO_ROOT)}: {undefined}"


# ---------------------------------------------------------------------------
# 2. Dependencies & .gitignore Hygiene
# ---------------------------------------------------------------------------
def test_audit_02_requirements_and_gitignore_hygiene():
    req_path = REPO_ROOT / "requirements.txt"
    gitignore_path = REPO_ROOT / ".gitignore"
    assert req_path.exists() and gitignore_path.exists()

    req_lines = [l.strip() for l in req_path.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    reqs = {re.split(r"[><=!~]", line)[0].strip().lower() for line in req_lines}

    stdlib = sys.stdlib_module_names
    local_roots = {"backend", "sign_engine", "ml", "nlp", "run", "stop", "tests"}
    alias_map = {"cv2": "opencv-python", "sklearn": "scikit-learn", "PIL": "pillow", "yaml": "pyyaml"}

    unlisted = []
    for folder in ("backend", "sign_engine", "ml", "nlp"):
        for py_file in (REPO_ROOT / folder).rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), str(py_file))
            for node in ast.walk(tree):
                mods: List[str] = []
                if isinstance(node, ast.Import):
                    mods = [n.name.split(".")[0] for n in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    mods = [node.module.split(".")[0]]
                for mod in mods:
                    pkg = alias_map.get(mod, mod).lower()
                    if mod not in stdlib and mod not in local_roots and pkg not in reqs and mod.lower() not in reqs:
                        unlisted.append((str(py_file.relative_to(REPO_ROOT)), mod))

    for root_py in ("run.py", "stop.py"):
        tree = ast.parse((REPO_ROOT / root_py).read_text(encoding="utf-8"), root_py)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    mod = alias.name.split(".")[0]
                    pkg = alias_map.get(mod, mod).lower()
                    if mod not in stdlib and mod not in local_roots and pkg not in reqs:
                        unlisted.append((root_py, mod))

    assert not unlisted, f"Unlisted third-party imports missing from requirements.txt: {unlisted}"

    gi = gitignore_path.read_text(encoding="utf-8")
    for pattern in (".venv/", "ppt_docs/", "scratch/", "uploads/*", "__pycache__/", ".pytest_cache/"):
        assert pattern in gi, f"Expected ignore pattern '{pattern}' missing from .gitignore"


# ---------------------------------------------------------------------------
# 3. Architecture & Documentation Sync
# ---------------------------------------------------------------------------
def test_audit_03_architecture_puml_and_docs_sync():
    puml = (REPO_ROOT / "architecture.puml").read_text(encoding="utf-8")
    assert 'title "UNMUTE - Real-Time AI Sign Language Translator - System Architecture"' in puml

    arrow_colors: List[str] = []
    uncolored_arrows: List[int] = []
    for lineno, line in enumerate(puml.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("'") or stripped.startswith("-"):
            continue
        if re.match(r"^[A-Za-z0-9_]+\s+(?:-[^\n>]*->|\.\.[^\n>]*\.\.>)\s+[A-Za-z0-9_]+", stripped):
            match = re.search(r"\[(#[0-9A-Fa-f]{6})\]", stripped)
            if not match:
                uncolored_arrows.append(lineno)
            else:
                arrow_colors.append(match.group(1).upper())

    assert not uncolored_arrows, f"Arrows without hex color at lines: {uncolored_arrows}"
    assert len(arrow_colors) >= 70
    assert len(arrow_colors) == len(set(arrow_colors)), "Duplicate arrow hex colors found in architecture.puml"

    handover = (REPO_ROOT / "reports" / "contributor_1_handover.md").read_text(encoding="utf-8")
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "StaticSignPredictor" in handover and "test_full_system_audit.py" in readme
    for rel_path in (
        "ml/inference/static_predictor.py",
        "ml/inference/CONTRACT.md",
        "ml/evaluation/integration_benchmark.py",
        "reports/week7_integration_benchmark.json",
    ):
        assert (REPO_ROOT / rel_path).exists(), f"Missing documented artifact: {rel_path}"


# ---------------------------------------------------------------------------
# 4. Frontend Integrity (static/)
# ---------------------------------------------------------------------------
def test_audit_04_frontend_js_dom_and_sign_guide():
    app_js = (REPO_ROOT / "static" / "app.js").read_text(encoding="utf-8")
    index_html = (REPO_ROOT / "static" / "index.html").read_text(encoding="utf-8")

    node_bin = shutil.which("node")
    if node_bin:
        for js_name in ("app.js", "three.min.js", "OrbitControls.js"):
            res = subprocess.run([node_bin, "--check", str(REPO_ROOT / "static" / js_name)], capture_output=True, text=True)
            assert res.returncode == 0, f"JS syntax check failed for {js_name}: {res.stderr}"

    dom_ids = set(re.findall(r'id=["\']([^"\']+)["\']', index_html))
    used_ids = set(re.findall(r"getElementById\(['\"]([^'\"]+)['\"]\)", app_js))
    missing_ids = sorted(uid for uid in used_ids if uid not in dom_ids)
    assert not missing_ids, f"DOM IDs queried in app.js missing from index.html: {missing_ids}"

    guide_match = re.search(r"const FALLBACK_SIGN_GUIDE = \{(.*?)\n\};", app_js, re.S)
    assert guide_match is not None
    guide_keys = set(k1 or k2 for k1, k2 in re.findall(r'^  (?:"([^"]+)"|([A-Za-z0-9_]+)):', guide_match.group(1), re.M))

    canonical_idx = app_js.index("function getCanonicalLandmarks(")
    canonical_cases = set(re.findall(r"case ['\"]([^'\"]+)['\"]:", app_js[canonical_idx:canonical_idx + 20000]))

    expected_alpha_digits = {chr(c) for c in range(ord("A"), ord("Z") + 1)} | {str(d) for d in range(10)}
    expected_10_phrases = {"I LOVE YOU", "PEACE", "OKAY", "THUMBS UP", "STOP", "HELLO", "THANK YOU", "YES", "NO", "PLEASE"}
    assert expected_alpha_digits.issubset(guide_keys)
    assert expected_10_phrases.issubset(guide_keys)
    assert expected_alpha_digits.issubset(canonical_cases)
    assert (expected_10_phrases | {"THUMBS DOWN"}).issubset(canonical_cases)


# ---------------------------------------------------------------------------
# 5. ML Assets, Checkpoints & Runtime Predictor
# ---------------------------------------------------------------------------
def test_audit_05_ml_assets_checkpoints_rf_and_example_cli():
    from ml.models.static_mlp import StaticASL_MLP, StaticISL_MLP
    from ml.legacy_rf_audit import audit_legacy_random_forest

    for split in ("train", "val", "test"):
        asl_npz = np.load(REPO_ROOT / "data" / f"asl_{split}.npz")
        isl_npz = np.load(REPO_ROOT / "data" / f"isl_{split}.npz")
        assert asl_npz["features"].shape[1] == 109 and np.all(np.isfinite(asl_npz["features"]))
        assert isl_npz["features"].shape[1] == 228 and np.all(np.isfinite(isl_npz["features"]))

    asl_model = StaticASL_MLP.load_checkpoint(str(REPO_ROOT / "models" / "asl_static_mlp.pt"), map_location="cpu")
    isl_model = StaticISL_MLP.load_checkpoint(str(REPO_ROOT / "models" / "isl_static_mlp.pt"), map_location="cpu")
    asl_model.eval()
    isl_model.eval()

    assert sum(p.numel() for p in asl_model.parameters()) == 133417
    assert sum(p.numel() for p in isl_model.parameters()) == 525100

    with torch.no_grad():
        asl_probs = torch.softmax(asl_model(torch.zeros((2, 109))), dim=-1)
        isl_probs = torch.softmax(isl_model(torch.zeros((2, 228))), dim=-1)
    assert torch.allclose(asl_probs.sum(dim=-1), torch.ones(2), atol=1e-4)
    assert torch.allclose(isl_probs.sum(dim=-1), torch.ones(2), atol=1e-4)

    assert audit_legacy_random_forest() is True

    cli_res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "ml" / "inference" / "example_usage.py")],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "UNMUTE StaticSignPredictor Example Usage" in cli_res.stdout
    assert '"predicted_sign"' in cli_res.stdout
    assert '"is_fallback"' in cli_res.stdout


# ---------------------------------------------------------------------------
# 6. Sign Engine Full Static & Dynamic Coverage (all 7 dynamic signs + control)
# ---------------------------------------------------------------------------
def test_audit_06_sign_engine_all_7_dynamic_signs_invariance_and_trainer(tmp_path):
    from sign_engine.temporal_tracker import TemporalGestureTracker
    from sign_engine.asl_classifier import ASLClassifier
    from sign_engine.gesture_trainer import GestureTrainer
    from sign_engine.landmark_extractor import SingleHandData

    def _run_sequence(ext_fn, lms_fn, ti_dist_fn, frames: int = 16) -> List[str]:
        tracker = TemporalGestureTracker(window_size=36, cooldown_seconds=0.1)
        hits = []
        for idx in range(frames):
            lms = lms_fn(idx)
            out = tracker.update(lms, ext_fn(idx), ti_dist_fn(idx), timestamp=100.0 + idx * 0.05)
            if out:
                hits.append(out)
        return hits

    # 1. THANK YOU: chin origin (y < 0.48), sweeping downward
    assert "THANK YOU" in _run_sequence(
        lambda i: [0.8, 0.9, 0.9, 0.9, 0.9],
        lambda i: _make_base_landmarks(0.5, 0.30 + i * 0.015, scale=0.12),
        lambda i: 0.4,
    )
    # 2. HELLO: open hand waving horizontally (>1 direction change)
    assert "HELLO" in _run_sequence(
        lambda i: [0.8, 0.9, 0.9, 0.9, 0.9],
        lambda i: _make_base_landmarks(0.5 + 0.06 * np.sin(i * 0.7), 0.65, scale=0.12),
        lambda i: 0.4,
    )
    # 3. YES: closed fist nodding vertically
    assert "YES" in _run_sequence(
        lambda i: [0.2, 0.1, 0.1, 0.1, 0.1],
        lambda i: _make_base_landmarks(0.5, 0.55 + 0.05 * np.sin(i * 0.7), scale=0.12),
        lambda i: 0.1,
    )
    # 4. NO: thumb-index distance snaps from >0.28 down to <0.20
    assert "NO" in _run_sequence(
        lambda i: [0.3, 0.2, 0.2, 0.2, 0.2],
        lambda i: _make_base_landmarks(0.5, 0.60, scale=0.12),
        lambda i: 0.36 if i < 8 else 0.10,
    )
    # 5. PLEASE: circular chest sweep (needs >=12 frames)
    assert "PLEASE" in _run_sequence(
        lambda i: [0.7, 0.9, 0.9, 0.9, 0.9],
        lambda i: _make_base_landmarks(0.5 + 0.04 * np.cos(i * 0.45), 0.62 + 0.04 * np.sin(i * 0.45), scale=0.12),
        lambda i: 0.4,
        frames=18,
    )
    # 6. J: pinky extended tracing downward curve
    def _j_lms(i):
        lms = _make_base_landmarks(0.5, 0.60, scale=0.12)
        lms[20] = (0.60 - 0.005 * i, 0.35 + 0.008 * i, 0.0)
        return lms

    assert "J" in _run_sequence(
        lambda i: [0.2, 0.1, 0.1, 0.1, 0.9],
        _j_lms,
        lambda i: 0.2,
    )
    # 7. Z: index extended zig-zag
    def _z_lms(i):
        lms = _make_base_landmarks(0.5, 0.60, scale=0.12)
        lms[8] = (0.45 + 0.05 * np.sin(i * 0.7), 0.35 + 0.004 * i, 0.0)
        return lms

    assert "Z" in _run_sequence(
        lambda i: [0.2, 0.9, 0.1, 0.1, 0.1],
        _z_lms,
        lambda i: 0.2,
    )
    # Negative stationary control: static held palm never fires HELLO / THANK YOU
    assert _run_sequence(
        lambda i: [0.8, 0.9, 0.9, 0.9, 0.9],
        lambda i: _make_base_landmarks(0.5, 0.65, scale=0.12),
        lambda i: 0.4,
    ) == []

    # Static classifier translation, scale & handedness invariance via SingleHandData & classify_hand
    clf = ASLClassifier(stability_threshold=1)
    base_palm = _make_base_landmarks(0.5, 0.5, 0.12)
    shifted_scaled_palm = _make_base_landmarks(0.25, 0.72, 0.18)
    mirrored_palm = [(1.0 - x, y, z) for (x, y, z) in base_palm]
    r_base = clf.classify_hand(SingleHandData(base_palm, base_palm, "Right", 0.95, (0.3, 0.3, 0.7, 0.7), (10, 10, 90, 90)))
    clf.reset_buffer()
    r_shifted = clf.classify_hand(SingleHandData(shifted_scaled_palm, shifted_scaled_palm, "Right", 0.95, (0.1, 0.5, 0.5, 0.9), (10, 10, 90, 90)))
    clf.reset_buffer()
    r_mirror = clf.classify_hand(SingleHandData(mirrored_palm, mirrored_palm, "Left", 0.95, (0.3, 0.3, 0.7, 0.7), (10, 10, 90, 90)))
    assert r_base.predicted_sign == r_shifted.predicted_sign
    assert r_base.predicted_sign in {"5", "STOP"} and r_mirror.predicted_sign in {"5", "STOP"}
    assert {p.label for p in r_base.top_predictions[:3]} == {p.label for p in r_mirror.top_predictions[:3]}

    # Isolated GestureTrainer save/load/predict
    trainer = GestureTrainer(data_dir=str(tmp_path / "custom"))
    assert trainer.add_batch_samples("WAVE_TEST", [_make_base_landmarks() for _ in range(5)]) == 5
    hf = trainer.feature_engineer.extract_features(_make_base_landmarks())
    pred = trainer.predict_custom(hf)
    assert pred is not None and pred[0] == "WAVE_TEST"


# ---------------------------------------------------------------------------
# 7. NLP Dual-Language Pipeline (nlp/)
# ---------------------------------------------------------------------------
def test_audit_07_nlp_dual_language_e2e():
    from ml.inference import StaticSignPredictor
    from nlp import Token, TokenNormalizer, SequenceBuffer, SentenceProcessor

    tok = Token(text=" hello ", confidence=1.4, sign_type="dynamic", language="ASL")
    assert tok.text == "HELLO" and tok.confidence == 1.0

    norm = TokenNormalizer()
    assert norm.normalize_text("thanks") == "THANK YOU"

    buf = SequenceBuffer(language="ASL", confidence_threshold=0.65, deduplication_window=0.8)
    assert buf.add_token(Token(text="I", confidence=0.95, timestamp=1.0, language="ASL")) is True
    assert buf.add_token(Token(text="I", confidence=0.95, timestamp=1.2, language="ASL")) is False  # debounced
    assert buf.add_token(Token(text="GO", confidence=0.90, timestamp=2.5, language="ASL")) is True
    buf.add_token(Token(text="HOME", confidence=0.92, timestamp=4.0, language="ASL"))
    buf.add_token(Token(text="YESTERDAY", confidence=0.91, timestamp=5.5, language="ASL"))

    proc = SentenceProcessor()
    asl_sent = proc.process_buffer(buf)
    assert "went" in asl_sent.lower() and asl_sent.endswith(".")

    # Language switch clears active buffer cleanly
    buf.set_language("ISL")
    assert len(buf.get_tokens()) == 0
    assert buf.add_token(Token(text="NAMASTE", confidence=0.9, timestamp=7.0, language="ISL")) is True
    buf.add_token(Token(text="I", confidence=0.9, timestamp=8.5, language="ISL"))
    buf.add_token(Token(text="HELP", confidence=0.9, timestamp=10.0, language="ISL"))
    buf.add_token(Token(text="YOU", confidence=0.9, timestamp=11.5, language="ISL"))
    isl_sent = proc.process_tokens(buf.get_tokens(), language="ISL")
    assert "namaste" in isl_sent.lower() and "help you" in isl_sent.lower()

    predictor = StaticSignPredictor(default_mode="ASL")
    res = predictor.predict(np.zeros(109, dtype=np.float32))
    roundtrip = Token.from_dict(res.to_token_dict(timestamp=12.0))
    assert roundtrip.language == "ASL"


# ---------------------------------------------------------------------------
# 8. Exhaustive FastAPI REST & WebSocket Contract Audit
# ---------------------------------------------------------------------------
def test_audit_08_fastapi_rest_ws_video_and_custom_crud(tmp_path, monkeypatch):
    import backend.main as backend_main
    from sign_engine.gesture_trainer import GestureTrainer

    uploads_tmp = tmp_path / "uploads"
    uploads_tmp.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(backend_main, "UPLOADS_DIR", str(uploads_tmp))
    monkeypatch.setattr(backend_main, "gesture_trainer", GestureTrainer(data_dir=str(tmp_path / "custom_data")))

    client = TestClient(backend_main.app)

    assert client.get("/").status_code == 200
    status = client.get("/api/status").json()
    assert status["status"] == "online" and status["dictionary_size"] == 47
    assert status["ml_models_loaded"]["asl_mlp"] is True

    dic = client.get("/api/dictionary").json()
    assert dic["total"] == 47

    bad_img_b64 = base64.b64encode(b"not_a_jpeg_or_png").decode("ascii")
    assert client.post("/api/predict-frame", json={"image_base64": bad_img_b64}).status_code == 400
    blank = np.zeros((120, 120, 3), dtype=np.uint8)
    ok, enc = cv2.imencode(".jpg", blank)
    assert ok
    blank_b64 = "data:image/jpeg;base64," + base64.b64encode(enc.tobytes()).decode("ascii")

    assert client.post("/api/predict-frame", json={"image_base64": blank_b64, "language": "FR"}).status_code == 400
    assert client.post("/api/predict-frame", json={"image_base64": blank_b64, "recognition_mode": "bad"}).status_code == 400
    for mode in ("hybrid", "mlp", "heuristic"):
        resp = client.post("/api/predict-frame", json={"image_base64": blank_b64, "recognition_mode": mode, "include_landmarks": False})
        assert resp.status_code == 200 and resp.json()["has_hands"] is False

    # Video upload + processing + streaming + all 4 subtitle exports
    sample_mp4 = REPO_ROOT / "sample_data" / "sample_sign.mp4"
    assert sample_mp4.exists()
    up_bad = client.post("/api/upload-video", files={"file": ("clip.txt", b"hello", "text/plain")})
    assert up_bad.status_code == 400

    with sample_mp4.open("rb") as fh:
        up = client.post("/api/upload-video", files={"file": ("sample_sign.mp4", fh, "video/mp4")})
    assert up.status_code == 200
    job_id = up.json()["job_id"]

    deadline = time.time() + 20.0
    final_status = None
    while time.time() < deadline:
        st = client.get(f"/api/video-status/{job_id}").json()
        if st["status"] in ("completed", "failed"):
            final_status = st
            break
        time.sleep(0.15)
    assert final_status is not None and final_status["status"] == "completed"
    assert client.get(f"/api/video-result/{job_id}").status_code == 200
    assert client.get(f"/api/video-file/{job_id}").status_code == 200
    for fmt in ("srt", "vtt", "json", "txt"):
        sub_r = client.get(f"/api/export-subtitles/{job_id}?format={fmt}")
        assert sub_r.status_code == 200
    assert client.get("/api/video-status/nonexistent-id").status_code == 404

    # Custom gesture CRUD in isolated tmp_path
    lms = [[float(x), float(y), float(z)] for (x, y, z) in _make_base_landmarks()]
    assert client.post("/api/custom-gesture/save", json={"gesture_name": "A", "landmarks_batch": [lms]}).status_code == 400
    assert client.post("/api/custom-gesture/save", json={"gesture_name": "CUSTOM_HI", "landmarks_batch": []}).status_code == 400
    saved = client.post("/api/custom-gesture/save", json={"gesture_name": "CUSTOM_HI", "landmarks_batch": [lms, lms, lms]})
    assert saved.status_code == 200 and saved.json()["total_samples"] == 3
    listed = [g["name"] for g in client.get("/api/custom-gesture/list").json()["gestures"]]
    assert "CUSTOM_HI" in listed
    assert client.delete("/api/custom-gesture/CUSTOM_HI").status_code == 200
    assert client.delete("/api/custom-gesture/CUSTOM_HI").status_code == 404

    # WebSocket live stream (config switch, invalid config, JSON & binary frames)
    with client.websocket_connect("/ws/live-stream") as ws:
        ws.send_json({"type": "config", "language": "ISL", "recognition_mode": "mlp"})
        assert ws.receive_json() == {"type": "config_ack", "language": "ISL", "recognition_mode": "mlp"}
        ws.send_json({"type": "config", "language": "INVALID"})
        assert "error" in ws.receive_json()
        ws.send_json({"image_base64": blank_b64})
        assert ws.receive_json()["has_hands"] is False
        ws.send_bytes(enc.tobytes())
        assert ws.receive_json()["has_hands"] is False


# ---------------------------------------------------------------------------
# 9. Launcher & Shutdown CLI Verification (run.py, stop.py)
# ---------------------------------------------------------------------------
def test_audit_09_launcher_and_shutdown_cli(monkeypatch):
    import run
    import stop

    assert run.UNMUTE_PORT == 8505 and stop.UNMUTE_PORT == 8505

    for script in ("run.py", "stop.py"):
        res = subprocess.run([sys.executable, str(REPO_ROOT / script), "--help"], capture_output=True, text=True, check=True)
        assert "8505" in res.stdout

    killed: List[int] = []
    calls = {"n": 0}

    def _fake_find(port: int):
        calls["n"] += 1
        return [99999] if (port == 8505 and calls["n"] == 1) else []

    monkeypatch.setattr(stop, "find_pids_on_port", _fake_find)
    monkeypatch.setattr(stop, "kill_pid", lambda pid: killed.append(pid))
    monkeypatch.setattr(time, "sleep", lambda _: None)
    monkeypatch.setattr(sys, "argv", ["stop.py", "--port", "8505"])

    stop.main()
    assert killed == [99999]


# ---------------------------------------------------------------------------
# 10. Reports & Benchmark Artifacts Audit (reports/)
# ---------------------------------------------------------------------------
def test_audit_10_reports_and_benchmark_schemas():
    reports = REPO_ROOT / "reports"
    asl_rep = json.loads((reports / "asl_evaluation_report.json").read_text(encoding="utf-8"))
    isl_rep = json.loads((reports / "isl_evaluation_report.json").read_text(encoding="utf-8"))
    comp_rep = json.loads((reports / "model_comparison_report.json").read_text(encoding="utf-8"))
    wk7_rep = json.loads((reports / "week7_integration_benchmark.json").read_text(encoding="utf-8"))

    for rep in (asl_rep, isl_rep):
        assert {"language", "accuracy", "macro_f1", "per_class_metrics", "confusion_matrix_image"}.issubset(rep.keys())
        assert 0.0 <= rep["accuracy"] <= 1.0
    assert {"asl_noise_robustness", "isl_noise_robustness", "baseline_comparison"}.issubset(comp_rep.keys())
    assert {"feature_parity", "latency_benchmark", "diverse_geometry_invariance"}.issubset(wk7_rep.keys())
    assert (reports / "contributor_1_handover.md").exists()
