"""
Temporal Gesture Tracker module for dynamic sign recognition.
Maintains a sliding window of hand positions, palm scale, movement velocities,
and trajectory vectors to detect motion signs while preventing collisions with
static ASL/ISL handshapes:
- 'HELLO' (Side-to-side waving motion of open hand)
- 'THANK YOU' (Hand starting near chin/mouth and sweeping forward/downward toward recipient)
- 'YES' (Fist nodding up and down at the wrist)
- 'NO' (Index and middle fingers snapping closed onto thumb)
- 'PLEASE' (Circular motion of flat open palm on chest)
- 'J' (Pinky tracing a 'J' downward hook trajectory)
- 'Z' (Index tracing a 'Z' three-stroke zigzag trajectory)
"""

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import time
import numpy as np


@dataclass
class FrameState:
    timestamp: float
    wrist_pos: Tuple[float, float, float]  # (x, y, z)
    index_tip_pos: Tuple[float, float, float]
    middle_tip_pos: Tuple[float, float, float]
    pinky_tip_pos: Tuple[float, float, float]
    palm_scale: float  # Distance between wrist and middle MCP (measures proximity to camera)
    finger_extensions: List[float]  # [thumb, index, middle, ring, pinky] [0..1]
    thumb_index_dist: float
    thumb_middle_dist: float
    secondary_wrist_pos: Optional[Tuple[float, float, float]] = None
    inter_hand_dist: float = 0.0
    language: str = "ASL"


class TemporalGestureTracker:
    """
    Detects multi-frame dynamic gestures across a rolling time-window while enforcing
    velocity gating, cooldown debouncing, and static-pose collision guards.
    """

    def __init__(
        self,
        window_size: int = 36,
        cooldown_seconds: float = 0.9,
        min_wrist_velocity: float = 0.12,
        inter_gesture_cooldown: Optional[float] = None,
    ):
        self.window_size = max(1, int(window_size))
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self.min_wrist_velocity = max(0.0, float(min_wrist_velocity))
        self.inter_gesture_cooldown = (
            max(0.0, float(inter_gesture_cooldown))
            if inter_gesture_cooldown is not None
            else min(self.cooldown_seconds * 0.5, 0.35)
        )
        self._history: deque[FrameState] = deque(maxlen=self.window_size)
        self._last_detected_time: Dict[str, float] = {}
        self._last_any_detected_time: Optional[float] = None

    @staticmethod
    def _validate_landmarks(landmarks: List[Tuple[float, float, float]], name: str = "landmarks") -> np.ndarray:
        pts = np.asarray(landmarks, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[0] != 21 or pts.shape[1] < 3:
            raise ValueError(f"Expected {name} with shape (21, >=3), got {pts.shape}.")
        if not np.all(np.isfinite(pts[:, :3])):
            raise ValueError(f"Expected finite coordinates in {name}.")
        return pts[:, :3]

    def update(
        self,
        landmarks: List[Tuple[float, float, float]],
        finger_extensions: List[float],
        thumb_index_dist: float,
        timestamp: Optional[float] = None,
        secondary_landmarks: Optional[List[Tuple[float, float, float]]] = None,
        language: str = "ASL",
    ) -> Optional[str]:
        """
        Update the temporal state and evaluate whether a dynamic sign was performed.
        Args:
            landmarks: 21 (x, y, z) primary hand landmarks.
            finger_extensions: [thumb, index, middle, ring, pinky] [0..1].
            thumb_index_dist: Distance between thumb tip and index tip.
            timestamp: Frame timestamp in seconds (defaults to time.time()).
            secondary_landmarks: Optional 21 (x, y, z) landmarks for bimanual ISL frames.
            language: Active recognition language ("ASL" or "ISL").
        Returns:
            Detected gesture string ('THANK YOU', 'HELLO', 'YES', 'NO', 'PLEASE', 'J', 'Z') or None.
        """
        if timestamp is None:
            timestamp = time.time()
        now = float(timestamp)
        if not math.isfinite(now):
            raise ValueError(f"Expected finite timestamp, got {timestamp!r}.")

        pts = self._validate_landmarks(landmarks, name="landmarks")
        ext_arr = np.asarray(finger_extensions, dtype=np.float32)
        if ext_arr.shape != (5,) or not np.all(np.isfinite(ext_arr)):
            raise ValueError(f"Expected 5 finite finger_extensions values, got {finger_extensions!r}.")
        ti_dist = float(thumb_index_dist)
        if not math.isfinite(ti_dist):
            raise ValueError(f"Expected finite thumb_index_dist, got {thumb_index_dist!r}.")

        sec_wrist: Optional[Tuple[float, float, float]] = None
        inter_hand_dist = 0.0
        if secondary_landmarks is not None:
            sec_pts = self._validate_landmarks(secondary_landmarks, name="secondary_landmarks")
            sec_wrist = (float(sec_pts[0][0]), float(sec_pts[0][1]), float(sec_pts[0][2]))
            inter_hand_dist = float(np.linalg.norm(pts[0] - sec_pts[0]))

        wrist = (float(pts[0][0]), float(pts[0][1]), float(pts[0][2]))
        index_tip = (float(pts[8][0]), float(pts[8][1]), float(pts[8][2]))
        middle_tip = (float(pts[12][0]), float(pts[12][1]), float(pts[12][2]))
        pinky_tip = (float(pts[20][0]), float(pts[20][1]), float(pts[20][2]))

        # Palm scale: distance between wrist [0] and middle MCP [9]
        palm_scale = float(np.linalg.norm(pts[0] - pts[9]))
        thumb_middle_dist = float(np.linalg.norm(pts[4] - pts[12]))

        state = FrameState(
            timestamp=now,
            wrist_pos=wrist,
            index_tip_pos=index_tip,
            middle_tip_pos=middle_tip,
            pinky_tip_pos=pinky_tip,
            palm_scale=palm_scale,
            finger_extensions=[float(v) for v in ext_arr.tolist()],
            thumb_index_dist=ti_dist,
            thumb_middle_dist=thumb_middle_dist,
            secondary_wrist_pos=sec_wrist,
            inter_hand_dist=inter_hand_dist,
            language=str(language or "ASL").strip().upper(),
        )
        self._history.append(state)

        if len(self._history) < 6:
            return None

        if (
            self.cooldown_seconds > 0.0
            and self._last_any_detected_time is not None
            and (now - self._last_any_detected_time) < self.inter_gesture_cooldown
        ):
            return None

        # Check dynamic gesture candidates in deterministic priority order
        detectors = (
            ("THANK YOU", self._detect_thank_you),
            ("HELLO", self._detect_waving),
            ("YES", self._detect_nodding_fist),
            ("NO", self._detect_snapping_no),
            ("PLEASE", self._detect_circular_motion),
            ("J", self._detect_j_curve),
            ("Z", self._detect_z_stroke),
        )
        for label, detector_fn in detectors:
            if self._is_available(label, now) and detector_fn():
                self._record_detection(label, now)
                return label

        return None

    def _window_speed(
        self,
        states: List[FrameState],
        pos_attr: str = "wrist_pos",
    ) -> Tuple[float, float, bool]:
        """
        Compute (mean_speed, peak_speed, has_valid_dt) in coordinate units / second
        for the given FrameState landmark attribute across recent frames.
        """
        if len(states) < 2:
            return 0.0, 0.0, False

        speeds: List[float] = []
        for prev, curr in zip(states[:-1], states[1:]):
            dt = curr.timestamp - prev.timestamp
            if dt > 1e-5:
                p_prev = np.asarray(getattr(prev, pos_attr), dtype=np.float32)
                p_curr = np.asarray(getattr(curr, pos_attr), dtype=np.float32)
                speeds.append(float(np.linalg.norm(p_curr - p_prev)) / dt)

        if not speeds:
            return 0.0, 0.0, False
        return float(np.mean(speeds)), float(np.max(speeds)), True

    def get_wrist_velocity_stats(self, lookback: int = 8) -> Dict[str, float]:
        """Return recent wrist speed/velocity statistics for boundary segmentation & UI gating."""
        recent = list(self._history)[-max(2, lookback):]
        mean_spd, peak_spd, has_dt = self._window_speed(recent, pos_attr="wrist_pos")
        latest_spd = 0.0
        vx_mean = 0.0
        vy_mean = 0.0
        if has_dt and len(recent) >= 2:
            vxs: List[float] = []
            vys: List[float] = []
            last_spd = 0.0
            for prev, curr in zip(recent[:-1], recent[1:]):
                dt = curr.timestamp - prev.timestamp
                if dt > 1e-5:
                    dx = curr.wrist_pos[0] - prev.wrist_pos[0]
                    dy = curr.wrist_pos[1] - prev.wrist_pos[1]
                    vxs.append(dx / dt)
                    vys.append(dy / dt)
                    last_spd = math.hypot(dx, dy) / dt
            if vxs:
                vx_mean = float(np.mean(vxs))
                vy_mean = float(np.mean(vys))
                latest_spd = last_spd

        return {
            "mean_speed": mean_spd,
            "peak_speed": peak_spd,
            "latest_speed": latest_spd,
            "vx_mean": vx_mean,
            "vy_mean": vy_mean,
        }

    def is_resting_pose(self, velocity_threshold: Optional[float] = None) -> bool:
        """True when recent wrist movement is quiescent (useful for sign boundary segmentation)."""
        thresh = self.min_wrist_velocity * 0.6 if velocity_threshold is None else float(velocity_threshold)
        stats = self.get_wrist_velocity_stats(lookback=6)
        return stats["peak_speed"] <= thresh

    def _passes_speed_gate(self, states: List[FrameState], pos_attr: str = "wrist_pos", factor: float = 1.0) -> bool:
        """Enforce active velocity threshold whenever valid frame timestamps advance."""
        _, peak_speed, has_valid_dt = self._window_speed(states, pos_attr=pos_attr)
        if not has_valid_dt or self.min_wrist_velocity <= 0.0:
            return True
        return peak_speed >= (self.min_wrist_velocity * factor)

    def get_dynamic_likelihoods(self) -> Dict[str, float]:
        """Return velocity- and hierarchy-gated likelihood scores [0..1] for continuous dynamic motion."""
        scores: Dict[str, float] = {}
        if len(self._history) < 8:
            return scores

        recent = list(self._history)
        avg_ext = float(np.mean([np.mean(s.finger_extensions[1:]) for s in recent[-6:]]))
        last_snap = recent[-1]

        # THANK YOU motion score: Requires flat open hand originating near chin/face with active motion
        if (
            avg_ext >= 0.58
            and last_snap.finger_extensions[1] >= 0.45
            and last_snap.finger_extensions[3] >= 0.45
            and last_snap.finger_extensions[4] >= 0.45
            and self._passes_speed_gate(recent, pos_attr="wrist_pos", factor=0.75)
        ):
            ys = [s.wrist_pos[1] for s in recent]
            scales = [s.palm_scale for s in recent]
            y_start = recent[0].wrist_pos[1]
            y_drop = max(ys) - min(ys)
            dy = recent[-1].wrist_pos[1] - y_start
            scale_grow = (scales[-1] - min(scales)) / (min(scales) + 1e-6) if min(scales) > 1e-5 else 0.0

            if y_start < 0.50 and ((dy >= 0.08 and y_drop >= 0.08) or scale_grow >= 0.18 or (dy >= 0.05 and scale_grow >= 0.10)):
                scores["THANK YOU"] = min(0.82, 0.45 + dy * 3.0 + scale_grow * 1.5)

        # HELLO motion score: Requires genuine side-to-side oscillation AND waving speed
        if (
            avg_ext >= 0.58
            and last_snap.finger_extensions[3] >= 0.45
            and last_snap.finger_extensions[4] >= 0.45
            and self._passes_speed_gate(recent, pos_attr="wrist_pos", factor=1.0)
        ):
            xs = [s.wrist_pos[0] for s in recent]
            dxs = np.diff(xs)
            sign_changes = sum(
                1 for i in range(len(dxs) - 1)
                if dxs[i] * dxs[i + 1] < -1e-6 and (abs(dxs[i]) + abs(dxs[i + 1])) > 0.005
            )
            x_span = max(xs) - min(xs)
            if sign_changes >= 1 and x_span >= 0.09:
                scores["HELLO"] = min(0.82, 0.45 + x_span * 3.5)

        return scores

    def _is_available(self, gesture: str, now: float) -> bool:
        if self.cooldown_seconds <= 0.0:
            return True
        last_t = self._last_detected_time.get(gesture)
        if last_t is None:
            return True
        return (now - last_t) > self.cooldown_seconds

    def _record_detection(self, gesture: str, now: float) -> None:
        self._last_detected_time[gesture] = now
        self._last_any_detected_time = now

    def _detect_thank_you(self) -> bool:
        """
        Detect ASL 'THANK YOU':
        Open flat hand originating near chin/face moves outward and forward/downward toward recipient.
        """
        recent = list(self._history)
        if len(recent) < 6:
            return False

        last_snap = recent[-1]
        if (
            last_snap.finger_extensions[1] < 0.45
            or last_snap.finger_extensions[3] < 0.48
            or last_snap.finger_extensions[4] < 0.48
        ):
            return False

        avg_ext = float(np.mean([np.mean(s.finger_extensions[1:]) for s in recent[-8:]]))
        if avg_ext < 0.55:
            return False

        for w_len in (8, 12, 16, 20, len(recent)):
            if len(recent) < w_len:
                continue
            sub = recent[-w_len:]

            y_start = sub[0].wrist_pos[1]
            y_end = sub[-1].wrist_pos[1]
            dy = y_end - y_start

            if y_start > 0.50:
                continue

            scale_start = sub[0].palm_scale
            scale_end = sub[-1].palm_scale
            d_scale = (scale_end - scale_start) / (scale_start + 1e-6) if scale_start > 1e-5 else 0.0

            ys = [s.wrist_pos[1] for s in sub]
            y_peak_to_trough = max(ys) - min(ys)

            is_forward_arc = (dy >= 0.08 and y_peak_to_trough >= 0.08) or (dy >= 0.05 and d_scale >= 0.10)
            if is_forward_arc and self._passes_speed_gate(sub, pos_attr="wrist_pos", factor=0.75):
                return True
            if d_scale >= 0.18:
                return True

        return False

    def _detect_waving(self) -> bool:
        """Detect side-to-side oscillation of an actively moving open palm ('HELLO')."""
        recent = list(self._history)
        if len(recent) < 8:
            return False

        last_snap = recent[-1]
        if last_snap.finger_extensions[3] < 0.45 or last_snap.finger_extensions[4] < 0.45:
            return False

        avg_ext = float(np.mean([np.mean(s.finger_extensions[1:]) for s in recent[-8:]]))
        if avg_ext < 0.50:
            return False

        if not self._passes_speed_gate(recent[-12:], pos_attr="wrist_pos", factor=1.0):
            return False

        xs = [s.wrist_pos[0] for s in recent]
        dxs = np.diff(xs)

        sign_changes = 0
        for i in range(len(dxs) - 1):
            if dxs[i] * dxs[i + 1] < -1e-6 and (abs(dxs[i]) + abs(dxs[i + 1])) > 0.004:
                sign_changes += 1

        x_span = max(xs) - min(xs)
        return (sign_changes >= 1 and x_span > 0.06) or (sign_changes >= 2 and x_span > 0.04)

    def _detect_nodding_fist(self) -> bool:
        """Detect vertical nodding oscillation of a closed fist ('YES'), excluding static THUMBS UP / fists."""
        recent = list(self._history)
        if len(recent) < 8:
            return False

        # Exclude static THUMBS UP posture where thumb stays extended high above a closed fist
        avg_thumb_ext = float(np.mean([s.finger_extensions[0] for s in recent[-6:]]))
        if avg_thumb_ext > 0.65:
            return False

        avg_ext = float(np.mean([np.mean(s.finger_extensions[1:]) for s in recent[-8:]]))
        if avg_ext > 0.42:
            return False

        if not self._passes_speed_gate(recent[-12:], pos_attr="wrist_pos", factor=1.0):
            return False

        ys = [s.wrist_pos[1] for s in recent]
        dys = np.diff(ys)

        sign_changes = 0
        for i in range(len(dys) - 1):
            if dys[i] * dys[i + 1] < -1e-6 and (abs(dys[i]) + abs(dys[i + 1])) > 0.003:
                sign_changes += 1

        y_span = max(ys) - min(ys)
        return (sign_changes >= 1 and y_span > 0.05) or (sign_changes >= 2 and y_span > 0.035)

    def _detect_snapping_no(self) -> bool:
        """Detect rapid closing of index & middle fingers onto thumb ('NO'), excluding open palms."""
        recent = list(self._history)
        if len(recent) < 8:
            return False

        # Ring & pinky should remain curled during 'NO' snap (prevents STOP/5 -> F transitions firing)
        if recent[-1].finger_extensions[3] > 0.55 or recent[-1].finger_extensions[4] > 0.55:
            return False

        dists = [s.thumb_index_dist for s in recent]
        first_half = float(np.mean(dists[:max(3, len(dists) // 2)]))
        second_half = float(np.mean(dists[-max(3, len(dists) // 2):]))
        latest_dist = dists[-1]

        return (
            first_half > 0.28
            and second_half < 0.20
            and (first_half - second_half) > 0.08
            and latest_dist <= first_half - 0.08
        )

    def _detect_circular_motion(self) -> bool:
        """Detect circular chest trajectory of an actively moving open palm ('PLEASE')."""
        recent = list(self._history)
        if len(recent) < 12:
            return False

        last_snap = recent[-1]
        if last_snap.finger_extensions[3] < 0.45 or last_snap.finger_extensions[4] < 0.45:
            return False

        avg_ext = float(np.mean([np.mean(s.finger_extensions[1:]) for s in recent[-8:]]))
        if avg_ext < 0.50:
            return False

        if not self._passes_speed_gate(recent[-12:], pos_attr="wrist_pos", factor=0.9):
            return False

        xs = [s.wrist_pos[0] for s in recent]
        ys = [s.wrist_pos[1] for s in recent]
        x_span = max(xs) - min(xs)
        y_span = max(ys) - min(ys)

        if x_span > 0.04 and y_span > 0.04:
            ratio = x_span / (y_span + 1e-6)
            return 0.35 < ratio < 2.8
        return False

    def _detect_j_curve(self) -> bool:
        """Detect pinky tracing downward curve ('J') with active fingertip motion (guards static 'I')."""
        recent = list(self._history)
        if len(recent) < 8:
            return False

        last_ext = recent[-1].finger_extensions
        if last_ext[4] < 0.55 or last_ext[1] > 0.45 or last_ext[2] > 0.45 or last_ext[3] > 0.45:
            return False

        if not self._passes_speed_gate(recent[-12:], pos_attr="pinky_tip_pos", factor=0.8):
            return False

        pts = [s.pinky_tip_pos for s in recent]
        ys = [p[1] for p in pts]
        xs = [p[0] for p in pts]
        moved_downward = pts[-1][1] > pts[0][1] + 0.015

        return moved_downward and (max(ys) - min(ys) > 0.06) and (max(xs) - min(xs) > 0.04)

    def _detect_z_stroke(self) -> bool:
        """Detect index tracing horizontal-diagonal-horizontal zigzag ('Z') with active tip velocity."""
        recent = list(self._history)
        if len(recent) < 8:
            return False

        last_ext = recent[-1].finger_extensions
        if last_ext[1] < 0.55 or last_ext[2] > 0.45 or last_ext[3] > 0.45 or last_ext[4] > 0.45:
            return False

        if not self._passes_speed_gate(recent[-12:], pos_attr="index_tip_pos", factor=0.8):
            return False

        xs = [s.index_tip_pos[0] for s in recent]
        dxs = np.diff(xs)

        sign_changes = 0
        for i in range(len(dxs) - 1):
            if dxs[i] * dxs[i + 1] < -1e-6 and abs(dxs[i]) > 0.003:
                sign_changes += 1

        return sign_changes >= 1 and (max(xs) - min(xs) > 0.06)

    def clear(self) -> None:
        """Reset temporal sliding history and cooldown memory on hand disappearance."""
        self._history.clear()
        self._last_detected_time.clear()
        self._last_any_detected_time = None
