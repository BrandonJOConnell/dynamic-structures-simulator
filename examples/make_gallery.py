"""
Regenerate the SVGs shown in the README (docs/img/).

Needs pdflatex and a PDF-to-SVG converter (pdf2svg, pdftocairo or dvisvgm) on your PATH.

    uv run python examples/make_gallery.py
"""

from pathlib import Path

from dynsim import (
    AppendageSpec,
    GroundDamperSpec,
    GroundSpringSpec,
    ScaleConnectionSpec,
    ScaleMassSpec,
    build_system,
    render_svg,
)

OUT = Path(__file__).resolve().parents[1] / "docs" / "img"
SEED = 111  # a seed whose draw shows every feature type clearly


def feature_types(kind: str) -> list:
    return [
        ScaleConnectionSpec(n=2, k_range=(0.5, 2.0), c_range=(0.5, 2.0)),  # k and c drawn independently
        GroundSpringSpec(n=1),  # a spring to ground, with no damper
        GroundDamperSpec(n=1),  # a damper to ground, with no spring
        ScaleMassSpec(n=(1, 2)),
        AppendageSpec(attach="top" if kind == "tower" else "random"),
    ]


baselines = {kind: build_system(kind, 5) for kind in ("tower", "chain")}

systems = {
    "baseline_tower": baselines["tower"],
    "baseline_chain": baselines["chain"],
    "random_tower": baselines["tower"].sample(SEED, feature_types=feature_types("tower")),
    "random_chain": baselines["chain"].sample(SEED, feature_types=feature_types("chain")),
}

for name, rs in systems.items():
    path = render_svg(rs, OUT / f"{name}.svg")
    print(f"wrote {path}")
    for line in rs.describe():
        print(f"    {line}")
