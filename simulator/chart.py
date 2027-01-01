"""Draw the README chart from one simulated test. Run with: python -m simulator.chart"""

from pathlib import Path

from ghost_ads.estimators import Result, ghost_ads, naive, predicted_ghost_ads
from simulator.simulate import Config, aggregate, simulate, truth

CHART = Path(__file__).parents[1] / "docs" / "lift.svg"
CONFIG, SEED = Config(n=1_000_000), 0  # the first seed, not a picked one
LEFT, SCALE, TOP, ROW = 190, 6.0, 118, 54  # pixels: start of the axis, per point of lift, first row, row height
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


def lift_chart(results: dict[str, Result], true: float, users: int) -> str:
    """Each method's relative lift and 95% interval against the true lift, as an SVG image."""

    def x(lift: float) -> float:
        return round(LEFT + 100 * lift * SCALE, 1)

    def text(at: float, y: float, words: str, style: str = "", color: str = INK) -> str:
        return f'<text x="{at}" y="{y}" fill="{color}" {style}>{words}</text>'

    bottom = TOP + ROW * len(results) - 20
    wrong = results["Naive"].relative.value
    title = f"The naive comparison reports {wrong:.0%} lift. The true lift is {true:.0%}."
    note = f"Lift among exposed users in one simulated test of {users:,} users. Lines are 95% intervals."
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 {bottom + 44}" font-size="14" role="img"'
        ' font-family="system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif">',
        f"<title>{title}</title>",
        '<rect width="100%" height="100%" rx="8" fill="#ffffff"/>',
        text(24, 34, title, 'font-size="18" font-weight="600"'),
        text(24, 56, note, color=MUTED),
    ]
    for tick in range(0, 81, 20):
        at = x(tick / 100)
        parts.append(f'<path d="M{at} {TOP - 26}V{bottom}" stroke="{GRID}"/>')
        parts.append(text(at, bottom + 22, f"{tick}%", 'text-anchor="middle"', MUTED))
    parts.append(f'<path d="M{x(true)} {TOP - 26}V{bottom}" stroke="{MUTED}" stroke-width="1.5" stroke-dasharray="6 4"/>')
    parts.append(text(x(true), TOP - 32, f"True lift {true:.0%}", 'text-anchor="middle"', MUTED))
    for i, (name, result) in enumerate(results.items()):
        y, lift, color = TOP + i * ROW, result.relative, ORANGE if name == "Naive" else BLUE
        parts.append(text(24, y + 5, name))
        parts.append(f'<path d="M{x(lift.low)} {y}H{x(lift.high)}" stroke="{color}" stroke-width="2"/>')
        parts.append(f'<circle cx="{x(lift.value)}" cy="{y}" r="6" fill="{color}" stroke="#ffffff" stroke-width="2"/>')
        parts.append(text(x(lift.high) + 10, y + 5, f"{lift.value:.0%}", 'font-weight="600"'))
    return "\n".join([*parts, "</svg>"]) + "\n"


def readme_chart() -> str:
    rows = aggregate(simulate(CONFIG, SEED))
    methods = {"Naive": naive, "Ghost ads": ghost_ads, "Predicted ghost ads": predicted_ghost_ads}
    return lift_chart({name: method(rows) for name, method in methods.items()}, truth(CONFIG).att.relative, CONFIG.n)


if __name__ == "__main__":
    CHART.parent.mkdir(exist_ok=True)
    CHART.write_text(readme_chart(), encoding="utf-8", newline="\n")
