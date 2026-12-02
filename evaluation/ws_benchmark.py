"""
UNMUTE Continuous WebSocket Latency & Three.js WebGL Lifecycle Benchmark (Week 7 Sub-task 7.2).

Profiles unimanual ASL vs. bimanual ISL round-trip WebSocket inference latency on dedicated
port 8505 (`ws://127.0.0.1:8505/ws/live-stream`, <= 30.0 ms SLA) using a real Uvicorn server
+ `websockets` sync client (or FastAPI TestClient in restricted environments), plus verifies
Three.js WebGL pause/resume tab-transition lifecycle in `static/app.js`.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, Iterator, List, Optional

import cv2
import numpy as np
import uvicorn
from websockets.sync.client import connect as ws_connect

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from evaluation.system_metrics import DEFAULT_PORT, compute_latency_summary
from ml.evaluation.integration_benchmark import _synthetic_hand
from sign_engine.landmark_extractor import HandResult, SingleHandData

DEFAULT_WS_SLA_MS = 30.0
DEFAULT_TARGET_20MS = 20.0


def _encode_sample_jpeg(width: int = 320, height: int = 240) -> bytes:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    ok, enc = cv2.imencode(".jpg", frame)
    if not ok:
        raise RuntimeError("Failed to encode sample JPEG frame")
    return enc.tobytes()


def _is_port_listening(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.25)
        return sock.connect_ex((host, port)) == 0


@contextmanager
def _live_uvicorn_server(host: str = "127.0.0.1", port: int = DEFAULT_PORT) -> Iterator[int]:
    """Start an ephemeral Uvicorn instance on `port` (default 8505) and tear it down cleanly."""
    import backend.main as bm

    if _is_port_listening(host, port):
        raise RuntimeError(
            f"Port {port} is already in use; stop existing server before running isolated WS benchmark."
        )

    config = uvicorn.Config(bm.app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.perf_counter() + 15.0
    while not server.started:
        if not thread.is_alive():
            raise RuntimeError(f"Uvicorn server failed to start on {host}:{port}")
        if time.perf_counter() > deadline:
            server.should_exit = True
            raise TimeoutError(f"Timed out waiting for Uvicorn on {host}:{port}")
        time.sleep(0.05)

    try:
        yield port
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


class _BenchmarkHandExtractor:
    """Fast deterministic extractor supplying synthetic 1-hand / 2-hand landmarks across frames."""

    def __init__(self, num_hands: int = 1):
        self._num_hands = num_hands
        self._step = 0
        self._base_p = _synthetic_hand(scale_x=1.0, scale_y=1.0, offset_x=0.0)
        self._base_s = _synthetic_hand(scale_x=1.0, scale_y=1.0, offset_x=-0.24)

    def extract(self, _img: np.ndarray) -> HandResult:
        self._step += 1
        dx = 0.04 * float(np.sin(self._step * 0.35))
        lm1 = [(float(x + dx), float(y), float(z)) for x, y, z in self._base_p]
        h1 = SingleHandData(lm1, lm1, "Right", 0.97, (0.25, 0.25, 0.75, 0.85), (80, 60, 240, 200))
        hands = [h1]
        if self._num_hands >= 2:
            lm2 = [(float(x - dx), float(y), float(z)) for x, y, z in self._base_s]
            h2 = SingleHandData(lm2, lm2, "Left", 0.96, (0.10, 0.25, 0.55, 0.85), (30, 60, 180, 200))
            hands.append(h2)
        return HandResult(hands=hands, has_hands=True, image_shape=(240, 320, 3))


def _stream_over_socket(
    ws_url: str,
    language: str,
    frame_bytes: bytes,
    iterations: int,
    warmup: int,
    recognition_mode: str = "hybrid",
) -> List[float]:
    """Connect to `ws_url`, negotiate language config, and measure round-trip frame latencies."""
    latencies_ms: List[float] = []
    with ws_connect(ws_url, open_timeout=10, close_timeout=5) as ws:
        ws.send(json.dumps({"type": "config", "language": language, "recognition_mode": recognition_mode}))
        ack = json.loads(ws.recv())
        if ack.get("type") != "config_ack" or ack.get("language") != language:
            raise AssertionError(f"Unexpected WebSocket config ack: {ack}")

        total = warmup + iterations
        for idx in range(total):
            t0 = time.perf_counter()
            ws.send(frame_bytes)
            raw_resp = ws.recv()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            payload = json.loads(raw_resp)
            if "error" in payload:
                raise RuntimeError(f"WebSocket inference error: {payload}")
            if idx >= warmup:
                latencies_ms.append(dt_ms)

        ws.send(json.dumps({"type": "clear_sequence"}))
        cleared = json.loads(ws.recv())
        if cleared.get("type") != "sequence_cleared":
            raise AssertionError(f"Unexpected clear response: {cleared}")
    return latencies_ms


def benchmark_websocket_port_8505(
    iterations: int = 60,
    warmup: int = 35,
    port: int = DEFAULT_PORT,
    sla_ms: float = DEFAULT_WS_SLA_MS,
) -> Dict[str, Any]:
    """
    Run continuous WebSocket latency benchmarks against `ws://127.0.0.1:{port}/ws/live-stream`
    covering unimanual ASL inference, bimanual ISL inference, and raw MediaPipe empty-ROI I/O.
    """
    if iterations < 1 or warmup < 0:
        raise ValueError("iterations must be >= 1 and warmup must be >= 0")

    import backend.main as bm

    frame_bytes = _encode_sample_jpeg()
    ws_url = f"ws://127.0.0.1:{port}/ws/live-stream"
    orig_ext = bm.extractor
    orig_dual = bm.dual_extractor

    profiles: Dict[str, Any] = {}
    with _live_uvicorn_server("127.0.0.1", port):
        try:
            # 1. ASL Unimanual continuous inference stream
            bm.extractor = _BenchmarkHandExtractor(num_hands=1)  # type: ignore[assignment]
            asl_samples = _stream_over_socket(ws_url, "ASL", frame_bytes, iterations=iterations, warmup=warmup)
            asl_sum = compute_latency_summary("asl_unimanual_ws", asl_samples, warmup=warmup, budget_ms=sla_ms)
            profiles["asl_unimanual_ws"] = {
                **asl_sum.to_dict(),
                "within_20ms_target": asl_sum.p95_ms <= DEFAULT_TARGET_20MS,
                "within_30ms_sla": asl_sum.within_budget,
            }

            # 2. ISL Bimanual continuous inference stream
            bm.dual_extractor = _BenchmarkHandExtractor(num_hands=2)  # type: ignore[assignment]
            isl_samples = _stream_over_socket(ws_url, "ISL", frame_bytes, iterations=iterations, warmup=warmup)
            isl_sum = compute_latency_summary("isl_bimanual_ws", isl_samples, warmup=warmup, budget_ms=sla_ms)
            profiles["isl_bimanual_ws"] = {
                **isl_sum.to_dict(),
                "within_20ms_target": isl_sum.p95_ms <= DEFAULT_TARGET_20MS,
                "within_30ms_sla": isl_sum.within_budget,
            }

            # 3. Unmocked MediaPipe decode + extraction socket round-trip baseline
            bm.extractor = orig_ext
            bm.dual_extractor = orig_dual
            raw_samples = _stream_over_socket(ws_url, "ASL", frame_bytes, iterations=min(iterations, 25), warmup=5)
            raw_sum = compute_latency_summary("raw_mediapipe_blank_ws", raw_samples, warmup=5, budget_ms=sla_ms)
            profiles["raw_mediapipe_blank_ws"] = {
                **raw_sum.to_dict(),
                "within_20ms_target": raw_sum.p95_ms <= DEFAULT_TARGET_20MS,
                "within_30ms_sla": raw_sum.within_budget,
            }
        finally:
            bm.extractor = orig_ext
            bm.dual_extractor = orig_dual

    asl_p95 = profiles["asl_unimanual_ws"]["p95_ms"]
    isl_p95 = profiles["isl_bimanual_ws"]["p95_ms"]
    return {
        "ws_url": ws_url,
        "profiles": profiles,
        "asl_vs_isl_comparison": {
            "asl_mean_ms": profiles["asl_unimanual_ws"]["mean_ms"],
            "asl_p95_ms": asl_p95,
            "asl_fps": profiles["asl_unimanual_ws"]["estimated_max_fps"],
            "isl_mean_ms": profiles["isl_bimanual_ws"]["mean_ms"],
            "isl_p95_ms": isl_p95,
            "isl_fps": profiles["isl_bimanual_ws"]["estimated_max_fps"],
            "bimanual_p95_delta_ms": round(isl_p95 - asl_p95, 4),
            "all_inference_within_30ms_sla": (asl_p95 <= sla_ms and isl_p95 <= sla_ms),
            "all_within_30ms_sla": all(p["within_30ms_sla"] for p in profiles.values()),
        },
    }


def audit_threejs_tab_lifecycle(cycles: int = 10) -> Dict[str, Any]:
    """
    Verify ThreeHandVisualizer WebGL context reuse and pause/resume lifecycle across
    repeated `camera-tab` / `practice-tab` / `dictionary-tab` transitions in `static/app.js`.
    """
    node_bin = shutil.which("node")
    if not node_bin:
        return {"verified": False, "reason": "node binary unavailable", "leaks_detected": False}

    app_js = (pathlib.Path(REPO_ROOT) / "static" / "app.js").read_text(encoding="utf-8")
    probe_code = """
let rendererCount = 0;
let rafSeq = 1;
const activeRafs = new Set();
global.requestAnimationFrame = () => { const id = rafSeq++; activeRafs.add(id); return id; };
global.cancelAnimationFrame = (id) => { activeRafs.delete(id); };
global.performance = { now: () => Date.now() };
global.document = {
  addEventListener() {},
  getElementById() { return null; },
  querySelectorAll() { return []; },
  createElement() { return { style: {}, appendChild() {}, innerHTML: '' }; },
};
global.window = global;
global.THREE = {
  Scene: class { add() {} },
  PerspectiveCamera: class { constructor() { this.position = { set() {} }; } lookAt() {} },
  WebGLRenderer: class {
    constructor() { rendererCount++; }
    setSize() {}
    setPixelRatio() {}
    render() {}
    dispose() {}
  },
  AmbientLight: class {},
  DirectionalLight: class { constructor() { this.position = { set() {} }; } },
  SphereGeometry: class {},
  CylinderGeometry: class {},
  BufferGeometry: class { setAttribute() {} setIndex() {} computeVertexNormals() {} },
  BufferAttribute: class {},
  MeshStandardMaterial: class {},
  MeshPhysicalMaterial: class {},
  Mesh: class {
    constructor() { this.position = { set() {}, copy() {} }; this.scale = { set() {} }; this.quaternion = { setFromUnitVectors() {} }; }
  },
  Vector3: class {
    constructor(x=0,y=0,z=0){ this.x=x; this.y=y; this.z=z; }
    subVectors(a,b){ this.x=a.x-b.x; this.y=a.y-b.y; this.z=a.z-b.z; return this; }
    addVectors(a,b){ this.x=a.x+b.x; this.y=a.y+b.y; this.z=a.z+b.z; return this; }
    multiplyScalar(s){ this.x*=s; this.y*=s; this.z*=s; return this; }
    length(){ return Math.hypot(this.x,this.y,this.z); }
    normalize(){ const l=this.length()||1; this.x/=l; this.y/=l; this.z/=l; return this; }
  },
  Quaternion: class {},
  OrbitControls: class { constructor(){ this.enableDamping=true; } update(){} dispose(){} },
  DoubleSide: 2,
};
""" + app_js + f"""
;
const mkCanvas = () => ({{ width: 200, height: 200 }});
const app = Object.create(UnmuteApp.prototype);
app.tabButtons = [];
app.tabContents = [];
app.bindStreamToElement = () => {{}};
app.startCamera = () => {{}};
app.startPracticeCamera = () => {{}};
app.nextPracticeChallenge = () => {{}};
app.startCustomCamera = () => {{}};
app.currentPracticeItem = 'A';
app.video = null;
app.canvas = null;
app.isCameraRunning = true;
app.cameraRefVisualizer3D = new ThreeHandVisualizer(mkCanvas(), {{ width: 130, height: 130 }});
app.practiceVisualizer3D = new ThreeHandVisualizer(mkCanvas(), {{ width: 150, height: 150 }});
app.practiceVisualizer3D.pause();

for (let i = 0; i < {int(cycles)}; i++) {{
  app.switchTab('practice-tab');
  if (!app.cameraRefVisualizer3D.isPaused || app.practiceVisualizer3D.isPaused) {{
    throw new Error('Failed pause/resume invariant on practice-tab');
  }}
  app.switchTab('dictionary-tab');
  if (!app.cameraRefVisualizer3D.isPaused || !app.practiceVisualizer3D.isPaused) {{
    throw new Error('Failed pause invariant on dictionary-tab');
  }}
  app.switchTab('camera-tab');
  if (app.cameraRefVisualizer3D.isPaused || !app.practiceVisualizer3D.isPaused) {{
    throw new Error('Failed pause/resume invariant on camera-tab');
  }}
}}
app.cameraRefVisualizer3D.dispose();
app.practiceVisualizer3D.dispose();
if (rendererCount !== 2) throw new Error('Expected exactly 2 WebGLRenderer instances across tab cycles, got ' + rendererCount);
console.log(JSON.stringify({{
  verified: true,
  tab_switch_cycles: {int(cycles)},
  renderer_instances_created: rendererCount,
  active_raf_after_dispose: activeRafs.size,
  leaks_detected: activeRafs.size !== 0
}}));
"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        probe_file = pathlib.Path(tmp_dir) / "webgl_lifecycle_probe.js"
        probe_file.write_text(probe_code, encoding="utf-8")
        proc = subprocess.run([node_bin, str(probe_file)], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Three.js WebGL lifecycle audit failed: {proc.stderr or proc.stdout}")
        return json.loads(proc.stdout.strip().splitlines()[-1])


def run_ws_and_3d_benchmark(
    iterations: int = 60,
    warmup: int = 35,
    port: int = DEFAULT_PORT,
    sla_ms: float = DEFAULT_WS_SLA_MS,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute port 8505 continuous WS benchmark + WebGL tab lifecycle check and save JSON."""
    ws_data = benchmark_websocket_port_8505(
        iterations=iterations,
        warmup=warmup,
        port=port,
        sla_ms=sla_ms,
    )
    webgl_data = audit_threejs_tab_lifecycle(cycles=10)
    report: Dict[str, Any] = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "port": port,
            "ws_url": ws_data["ws_url"],
            "transport": "uvicorn+websockets",
            "sla_ms": sla_ms,
            "target_20ms": DEFAULT_TARGET_20MS,
            "iterations": iterations,
            "warmup": warmup,
        },
        "websocket_benchmarks": ws_data["profiles"],
        "asl_vs_isl_comparison": ws_data["asl_vs_isl_comparison"],
        "frontend_webgl_audit": webgl_data,
    }
    if output_path:
        out = pathlib.Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="UNMUTE Port 8505 Continuous WS & WebGL Benchmark (Sub-task 7.2)")
    parser.add_argument("--iterations", type=int, default=60, help="Measured WS frames per profile (default: 60)")
    parser.add_argument("--warmup", type=int, default=35, help="Warmup WS frames per profile (default: 35)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Dedicated server port (default: 8505)")
    parser.add_argument("--sla-ms", type=float, default=DEFAULT_WS_SLA_MS, help="WebSocket SLA budget in ms (default: 30.0)")
    parser.add_argument(
        "--output",
        type=str,
        default="reports/ws_latency_report.json",
        help="Output JSON report path",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    res = run_ws_and_3d_benchmark(
        iterations=args.iterations,
        warmup=args.warmup,
        port=args.port,
        sla_ms=args.sla_ms,
        output_path=args.output,
    )
    comp = res["asl_vs_isl_comparison"]
    print(
        f"WS port {args.port} benchmark -> {args.output} | "
        f"ASL p95={comp['asl_p95_ms']} ms ({comp['asl_fps']} FPS) | "
        f"ISL p95={comp['isl_p95_ms']} ms ({comp['isl_fps']} FPS) | "
        f"<=30ms SLA: {comp['all_within_30ms_sla']}"
    )
