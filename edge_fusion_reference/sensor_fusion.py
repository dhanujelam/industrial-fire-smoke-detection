"""
Multi-Modal Fire & Smoke Sensor Fusion Engine (Reference Edge Module)
--------------------------------------------------------------------
Fuses visual CNN hazard scores (e.g., MobileNet-V2 or YOLOv11 confidence)
with ambient temperature and rate-of-rise (dT/dt) readings to suppress
false alarms caused by orange reflections, steam, or welding sparks.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque


@dataclass
class FusionConfig:
    temp_warning_c: float = 48.0
    temp_critical_c: float = 60.0
    temp_rise_c_per_sec: float = 0.8
    visual_weight: float = 0.65
    thermal_weight: float = 0.35
    alert_threshold: float = 0.62
    persistence_frames: int = 4


@dataclass
class FusionReading:
    timestamp_s: float
    visual_score: float   # 0.0 - 1.0 (max fire/smoke CNN probability)
    ambient_temp_c: float
    hazard_class: str = "fire"


@dataclass
class FusionDecision:
    fused_score: float
    thermal_score: float
    rate_of_rise_c_s: float
    state: str            # "NORMAL" | "WATCH" | "ALARM"
    alarm_active: bool


class HazardSensorFusion:
    def __init__(self, config: FusionConfig | None = None) -> None:
        self.cfg = config or FusionConfig()
        self._history: Deque[FusionReading] = deque(maxlen=30)
        self._hits = 0

    def _thermal_score(self, temp_c: float, ror: float) -> float:
        temp_norm = (temp_c - 30.0) / max(1.0, self.cfg.temp_critical_c - 30.0)
        temp_norm = max(0.0, min(1.0, temp_norm))
        ror_norm = max(0.0, min(1.0, ror / max(0.1, self.cfg.temp_rise_c_per_sec)))
        return min(1.0, 0.7 * temp_norm + 0.3 * ror_norm)

    def update(self, reading: FusionReading) -> FusionDecision:
        ror = 0.0
        if self._history:
            prev = self._history[0]
            dt = max(1e-3, reading.timestamp_s - prev.timestamp_s)
            ror = (reading.ambient_temp_c - prev.ambient_temp_c) / dt
        self._history.append(reading)

        vis = max(0.0, min(1.0, reading.visual_score))
        therm = self._thermal_score(reading.ambient_temp_c, ror)
        fused = self.cfg.visual_weight * vis + self.cfg.thermal_weight * therm

        # High-confidence visual + elevated heat or extreme thermal spike can escalate directly
        if reading.ambient_temp_c >= self.cfg.temp_critical_c:
            fused = max(fused, 0.80)

        if fused >= self.cfg.alert_threshold:
            self._hits += 1
        else:
            self._hits = max(0, self._hits - 1)

        if self._hits >= self.cfg.persistence_frames:
            state = "ALARM"
        elif fused >= self.cfg.alert_threshold * 0.75:
            state = "WATCH"
        else:
            state = "NORMAL"

        return FusionDecision(
            fused_score=round(fused, 3),
            thermal_score=round(therm, 3),
            rate_of_rise_c_s=round(ror, 3),
            state=state,
            alarm_active=(state == "ALARM"),
        )


def _demo() -> None:
    fusion = HazardSensorFusion()
    scenarios = [
        ("Normal room", [(t, 0.05, 29.0 + t * 0.01) for t in range(5)]),
        ("False visual glare (cool air)", [(10 + t, 0.78, 28.5) for t in range(5)]),
        ("Real fire (visual + rising heat)", [(20 + t, 0.84, 38.0 + t * 3.5) for t in range(6)]),
    ]
    for label, pts in scenarios:
        print(f"--- {label} ---")
        for ts, vis, temp in pts:
            d = fusion.update(FusionReading(timestamp_s=float(ts), visual_score=vis, ambient_temp_c=temp))
            print(f"  t={ts:>2}s vis={vis:.2f} temp={temp:.1f}C -> fused={d.fused_score:.3f} therm={d.thermal_score:.3f} state={d.state}")


if __name__ == "__main__":
    _demo()
