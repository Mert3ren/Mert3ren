"""Rebuild the article's SVG from measured timings using only the standard library."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUDGET = 1000 / 30


def main():
    with (HERE / "example/samples.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    series = {}
    for side in (320, 640):
        values = [
            float(r["latency_ms"])
            for r in rows
            if r["backend"] == "cpu" and int(r["width"]) == int(r["height"]) == side
        ]
        if len(values) != 100 or not all(0 < v < 110 for v in values):
            raise ValueError("Expected the two 100-call CPU traces from the published experiment")
        series[side] = values

    def x(index):
        return 68 + index * 782 / 99

    def y(ms):
        return 346 - ms * 2.3

    parts = [
        """<svg xmlns="http://www.w3.org/2000/svg" width="900" height="414" viewBox="0 0 900 414">
<title>YOLO11n CPU inference latency per call</title>
<desc>One call at 320 pixels and all calls at 640 pixels took longer than 33.33 milliseconds.</desc>
<rect width="900" height="414" rx="16" fill="#0b2630"/>
<g font-family="Arial, Helvetica, sans-serif" fill="#f5fbfe">
<text x="27" y="39" font-size="23" font-weight="bold">YOLO11n latency on a cloud CPU</text>
<text x="28" y="66" font-size="15" fill="#bed3db">Batch 1  /  2 threads  /  100 timed calls per input size</text>"""
    ]
    colors = {320: "#68ebc5", 640: "#90bcff"}
    for side, offset in [(320, 562), (640, 727)]:
        parts.append(
            f'<circle cx="{offset}" cy="34" r="5" fill="{colors[side]}"/>'
            f'<text x="{offset + 13}" y="40" font-size="16">{side} × {side}</text>'
        )
    for v in range(0, 101, 20):
        parts.append(
            f'<path d="M68 {y(v)}H850" stroke="#32505b"/>'
            f'<text x="53" y="{y(v) + 5}" font-size="14" fill="#bed3db" text-anchor="end">{v}</text>'
        )
    parts.append('<text x="32" y="94" font-size="14" fill="#bed3db">ms</text>')
    for i in [1, 20, 40, 60, 80, 100]:
        parts.append(
            f'<text x="{x(i - 1)}" y="370" font-size="14" fill="#bed3db" text-anchor="middle">{i}</text>'
        )
    parts.append(
        '<text x="458" y="398" font-size="15" fill="#bed3db" text-anchor="middle">Timed call in each run</text>'
    )
    for side, values in series.items():
        pts = " ".join(f"{x(j):.2f},{y(v):.2f}" for j, v in enumerate(values))
        parts.append(
            f'<polyline fill="none" stroke="{colors[side]}" stroke-width="2.4" '
            f'stroke-linejoin="round" points="{pts}"/>'
        )
    peak = max(series[320])
    px, py = x(series[320].index(peak)), y(peak)
    parts.append(f'''<path d="M68 {y(BUDGET):.2f}H850" stroke="#ffca76" stroke-width="1.7" stroke-dasharray="6 5"/>
<rect x="628" y="258" width="223" height="23" fill="#0b2630"/>
<text x="843" y="275" text-anchor="end" font-size="15" fill="#ffca76">30 FPS budget · 33.33 ms</text>
<circle cx="{px}" cy="{py}" r="5" stroke="#0b2630" stroke-width="2" fill="#68ebc5"/>
<path d="M{px + 4} {py - 4}l15 -12h8" stroke="#68ebc5" fill="none"/>
<text x="{px + 33}" y="{py - 11}" fill="#68ebc5" font-size="15" font-weight="bold">{peak:.2f} ms</text>
</g></svg>''')
    (HERE / "latency.svg").write_text("\n".join(parts) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
