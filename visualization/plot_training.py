"""Generate a self-contained HTML + SVG training report from logs/train.csv (no extra deps).

Run: python -m visualization.plot_training logs/train.csv --out logs/training_report.html
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def _read_csv(path: Path) -> list[dict[str, float]]:
    rows = []
    with open(path, newline="") as f:
        for raw in csv.DictReader(f):
            row = {}
            for k, v in raw.items():
                try:
                    row[k] = float(v)
                except (TypeError, ValueError):
                    pass
            rows.append(row)
    return rows


def _svg_chart(
    title: str,
    xs: list[float],
    series: list[tuple[str, list[float], str]],
    y_min: float | None = None,
    y_max: float | None = None,
    width: int = 560,
    height: int = 240,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 56, 20, 34, 38
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b

    all_y = [v for _, ys, _ in series for v in ys]
    if not xs or not all_y:
        return f"<div class='card'><h3>{title}</h3><p>No data</p></div>"

    lo = min(all_y) if y_min is None else y_min
    hi = max(all_y) if y_max is None else y_max
    if abs(hi - lo) < 1e-9:
        lo -= 1.0
        hi += 1.0

    x0, x1 = min(xs), max(xs)
    if abs(x1 - x0) < 1e-9:
        x1 = x0 + 1.0

    def sx(x: float) -> float:
        return pad_l + (x - x0) / (x1 - x0) * pw

    def sy(y: float) -> float:
        return pad_t + ph - (y - lo) / (hi - lo) * ph

    lines = [
        f"<svg viewBox='0 0 {width} {height}' width='100%' height='{height}' xmlns='http://www.w3.org/2000/svg'>",
        f"<rect width='{width}' height='{height}' rx='8' fill='#141824'/>",
        f"<text x='{pad_l}' y='22' fill='#e6edf7' font-size='14' font-weight='600' font-family='monospace'>{title}</text>",
    ]

    # Grid lines & y labels
    for i in range(5):
        frac = i / 4
        yv = lo + frac * (hi - lo)
        yp = sy(yv)
        lines.append(f"<line x1='{pad_l}' y1='{yp:.1f}' x2='{width - pad_r}' y2='{yp:.1f}' stroke='#262e42' stroke-width='1'/>")
        lines.append(f"<text x='{pad_l - 8}' y='{yp + 4:.1f}' text-anchor='end' fill='#8a96b0' font-size='11' font-family='monospace'>{yv:.2g}</text>")

    # X axis labels
    for i in range(5):
        xv = x0 + (i / 4) * (x1 - x0)
        xp = sx(xv)
        label = f"{xv / 1000:.0f}k" if xv >= 1000 else f"{xv:.0f}"
        lines.append(f"<text x='{xp:.1f}' y='{height - 12}' text-anchor='middle' fill='#8a96b0' font-size='11' font-family='monospace'>{label}</text>")

    # Series polylines
    legend_x = width - pad_r
    for name, ys, color in reversed(series):
        pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs, ys))
        lines.append(f"<polyline fill='none' stroke='{color}' stroke-width='2.2' points='{pts}'/>")
        lines.append(f"<text x='{legend_x}' y='22' text-anchor='end' fill='{color}' font-size='11' font-family='monospace'>{name}</text>")
        legend_x -= len(name) * 7 + 16

    lines.append("</svg>")
    return f"<div class='card'>{''.join(lines)}</div>"


def build_report(csv_path: Path, out_path: Path) -> Path:
    rows = _read_csv(csv_path)
    xs = [r["step"] for r in rows if "step" in r]

    charts = []
    win_series = []
    if rows and "eval_win_rate" in rows[0]:
        win_series.append(("Std Win%", [r["eval_win_rate"] * 100 for r in rows], "#5eead4"))
    if rows and "eval_pro_win_rate" in rows[0]:
        win_series.append(("Pro Win%", [r["eval_pro_win_rate"] * 100 for r in rows], "#fbbf24"))
    charts.append(_svg_chart("Evaluation Win Rate (%)", xs, win_series, y_min=0.0, y_max=100.0))

    diff_series = []
    if rows and "eval_mean_diff" in rows[0]:
        diff_series.append(("Eval Diff", [r["eval_mean_diff"] for r in rows], "#60a5fa"))
    if rows and "train_return" in rows[0]:
        diff_series.append(("Train Return", [r["train_return"] for r in rows], "#c084fc"))
    charts.append(_svg_chart("Score Differential & Train Return", xs, diff_series, y_min=-5.0, y_max=5.0))

    if rows and "mean_loss" in rows[0]:
        charts.append(_svg_chart("TD Loss", xs, [("Loss", [r["mean_loss"] for r in rows], "#f87171")]))
    if rows and "mean_q" in rows[0]:
        charts.append(_svg_chart("Mean Max-Q Value", xs, [("Mean Q", [r["mean_q"] for r in rows], "#34d399")]))

    latest = rows[-1] if rows else {}
    summary_items = "".join(
        f"<div class='stat'><span>{k}</span><strong>{v:.3f}</strong></div>"
        for k, v in latest.items()
    )

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Neural Pong Training Report</title>
<style>
  body {{ margin: 0; padding: 24px; background: #0c0e14; color: #e6edf7; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  h1 {{ margin: 0 0 8px; font-size: 20px; }}
  .sub {{ color: #8a96b0; font-size: 13px; margin-bottom: 20px; }}
  .stats {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 20px; }}
  .stat {{ background: #141824; border: 1px solid #262e42; border-radius: 8px; padding: 10px 14px; }}
  .stat span {{ display: block; font-size: 11px; color: #8a96b0; }}
  .stat strong {{ font-size: 15px; color: #5eead4; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; }}
  .card {{ background: #141824; border: 1px solid #262e42; border-radius: 10px; padding: 8px; }}
</style>
</head>
<body>
  <h1>Neural Pong — Training Report</h1>
  <div class="sub">Source: {csv_path} ({len(rows)} eval checkpoints)</div>
  <div class="stats">{summary_items}</div>
  <div class="grid">{''.join(charts)}</div>
</body>
</html>"""

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html)
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description="Render an HTML/SVG training report from a CSV log.")
    p.add_argument("csv", nargs="?", default="logs/train.csv")
    p.add_argument("--out", default="logs/training_report.html")
    args = p.parse_args()
    out = build_report(Path(args.csv), Path(args.out))
    print(f"Wrote training report to {out}")


if __name__ == "__main__":
    main()
