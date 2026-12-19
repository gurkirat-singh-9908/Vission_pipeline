"""Rolling FPS, per-stage latency, state breakdown, and auditor metrics."""

from __future__ import annotations

from collections import Counter, defaultdict, deque


class PipelineMetrics:
    """Accumulates runtime performance and tracking quality metrics."""

    def __init__(self, fps_window: int = 60) -> None:
        self._frame_times: deque[float] = deque(maxlen=max(1, fps_window))
        self._all_frame_ms: list[float] = []
        self._stage_ms: dict[str, list[float]] = defaultdict(list)
        self._state_counts: Counter[str] = Counter()
        self._audit_ok = 0
        self._audit_disagree = 0
        self._audit_corrections = 0

    def record_stage(self, name: str, elapsed_s: float) -> None:
        """Record elapsed time in seconds for a named pipeline stage."""
        self._stage_ms[name].append(max(0.0, elapsed_s * 1000.0))

    def record_frame(self, elapsed_s: float, state: str) -> None:
        """Record total frame latency and tracker state."""
        ms = max(1e-6, elapsed_s * 1000.0)
        self._frame_times.append(ms)
        self._all_frame_ms.append(ms)
        self._state_counts[state] += 1

    def record_audit(self, agreed: bool, corrected: bool = False) -> None:
        """Record one delayed auditor comparison result."""
        if agreed:
            self._audit_ok += 1
        else:
            self._audit_disagree += 1
        if corrected:
            self._audit_corrections += 1

    @property
    def rolling_fps(self) -> float:
        """Instantaneous rolling FPS over the last `fps_window` frames."""
        if not self._frame_times:
            return 0.0
        avg_ms = sum(self._frame_times) / len(self._frame_times)
        return 1000.0 / max(1e-6, avg_ms)

    @property
    def total_frames(self) -> int:
        return len(self._all_frame_ms)

    def summary(self) -> str:
        """Return a multi-line end-of-run summary report."""
        total = self.total_frames
        if total == 0:
            return "No frames processed."

        avg_ms = sum(self._all_frame_ms) / total
        max_ms = max(self._all_frame_ms)
        avg_fps = 1000.0 / max(1e-6, avg_ms)
        min_fps = 1000.0 / max(1e-6, max_ms)

        lines = [
            "=== Pipeline Summary ===",
            f"Frames processed : {total}",
            f"FPS (avg / min)  : {avg_fps:.2f} / {min_fps:.2f} (avg {avg_ms:.2f} ms/frame)",
            "Per-stage latency (avg ms):",
        ]
        for name, values in sorted(self._stage_ms.items()):
            lines.append(f"  - {name:<14}: {sum(values) / len(values):.3f} ms")

        lines.append("State distribution:")
        for state in ("TRACKING", "COASTING", "LOST"):
            count = self._state_counts.get(state, 0)
            pct = 100.0 * count / total
            lines.append(f"  - {state:<14}: {count:>5} ({pct:5.1f}%)")

        extra_states = sorted(set(self._state_counts) - {"TRACKING", "COASTING", "LOST"})
        for state in extra_states:
            count = self._state_counts[state]
            lines.append(f"  - {state:<14}: {count:>5} ({100.0 * count / total:5.1f}%)")

        audits = self._audit_ok + self._audit_disagree
        if audits > 0:
            agree_rate = 100.0 * self._audit_ok / audits
            lines.append(
                f"Auditor checks   : {audits} total, {self._audit_ok} OK, "
                f"{self._audit_disagree} disagree, {self._audit_corrections} corrections "
                f"({agree_rate:.1f}% agreement)"
            )
        else:
            lines.append("Auditor checks   : 0 (disabled or no delayed results yet)")
        return "\n".join(lines)
