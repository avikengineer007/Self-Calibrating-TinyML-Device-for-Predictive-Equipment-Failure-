"""Minimal self-contained HTML telemetry and alert dashboard generator."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Sequence

from ml.pipeline import PipelineDecision


def render_dashboard(decisions: Sequence[PipelineDecision], out_path: str | Path) -> Path:
    """Render a minimal HTML dashboard summarizing telemetry, health index, and alerts."""
    rows_html: list[str] = []
    n_faults = sum(1 for d in decisions if d.status in ("EQUIPMENT_FAULT", "SENSOR_FAULT"))
    n_drifts = sum(1 for d in decisions if d.status == "DRIFT_CALIBRATED")
    latest_hi = decisions[-1].health_index if decisions else 100.0

    for d in decisions:
        badge_color = {
            "NORMAL": "#1f883d",
            "DRIFT_CALIBRATED": "#0969da",
            "EQUIPMENT_FAULT": "#cf222e",
            "SENSOR_FAULT": "#9a6700",
        }.get(d.status, "#57606a")
        rul_str = f"{d.rul_windows:.1f} win" if d.rul_windows is not None else "—"
        reasons_str = html.escape("; ".join(d.reasons))
        rows_html.append(
            f"<tr>"
            f"<td>{d.window_idx}</td>"
            f"<td><span style='color:#fff;background:{badge_color};padding:2px 6px;border-radius:4px;font-size:12px'>{html.escape(d.status)}</span></td>"
            f"<td>{html.escape(d.mode)}</td>"
            f"<td>{d.health_index:.1f}%</td>"
            f"<td>{rul_str}</td>"
            f"<td>{html.escape(d.dominant_band)}</td>"
            f"<td>{'YES' if d.tier2_woken else 'no'}</td>"
            f"<td>{'FROZEN' if d.calibration_frozen else 'active'}</td>"
            f"<td>{reasons_str}</td>"
            f"</tr>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Self-Calibrating TinyML Predictive Maintenance Dashboard</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px; background: #f6f8fa; color: #1f2328; }}
  .cards {{ display: flex; gap: 16px; margin-bottom: 20px; }}
  .card {{ background: #fff; border: 1px solid #d0d7de; border-radius: 8px; padding: 14px 18px; min-width: 150px; }}
  .card h3 {{ margin: 0 0 6px 0; font-size: 13px; color: #57606a; }}
  .card .val {{ font-size: 24px; font-weight: 700; }}
  table {{ width: 100%; border-collapse: collapse; background: #fff; border: 1px solid #d0d7de; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #d0d7de; text-align: left; font-size: 13px; }}
  th {{ background: #f0f3f6; }}
</style>
</head>
<body>
  <h1>Self-Calibrating TinyML Edge Telemetry</h1>
  <div class="cards">
    <div class="card"><h3>Windows Processed</h3><div class="val">{len(decisions)}</div></div>
    <div class="card"><h3>Latest Health Index</h3><div class="val">{latest_hi:.1f}%</div></div>
    <div class="card"><h3>Drift Calibrations</h3><div class="val">{n_drifts}</div></div>
    <div class="card"><h3>Fault / Sensor Alerts</h3><div class="val">{n_faults}</div></div>
  </div>
  <table>
    <thead>
      <tr>
        <th>Window</th><th>Status</th><th>Mode</th><th>Health</th>
        <th>RUL</th><th>Band</th><th>Tier-2 AE</th><th>Calibration</th><th>Explanation</th>
      </tr>
    </thead>
    <tbody>
      {"".join(rows_html)}
    </tbody>
  </table>
</body>
</html>
"""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(doc, encoding="utf-8")
    return p
