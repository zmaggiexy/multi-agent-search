"""Regenerate the temperature figure from the anonymized game records."""
from pathlib import Path
from analyze import load, summary


def temperature_svg(groups):
    colors = ["#13766c", "#dbe6ee", "#bc4932"]
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="354" viewBox="0 0 900 354" role="img">',
             '<title>Temperature sweep on 200 games per policy</title>',
             '<rect width="900" height="354" rx="16" fill="#f6f9fc"/>',
             '<g font-family="system-ui, sans-serif" fill="#18344b">']

    def label(x, y, text, size=15, weight=500, anchor="start"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                     f'text-anchor="{anchor}">{text}</text>')

    label(24, 36, "Opponent temperature", 22, 700)
    label(876, 35, "200 games per setting", 15, 500, "end")
    label(27, 74, "T", 14, 700)
    for x, color, title in zip([98, 188, 294], colors, ["Wins", "Draws", "Losses"]):
        parts.append(f'<rect x="{x}" y="62" width="14" height="14" rx="3" fill="{color}"/>')
        label(x + 21, 74, title, 14)
    label(747, 74, "W / D / L", 14, 600, "end")
    label(872, 74, "Points", 14, 600, "end")
    for i, t in enumerate(["0.1", "0.25", "0.5", "1", "2", "5"]):
        w, d, l, points, _ = summary(groups["comparison", "softmax-" + t])
        y = 103 + 43 * i
        weight = 750 if t == "1" else 500
        if t == "1":
            parts.append(f'<rect x="12" y="{y-19}" width="876" height="39" rx="6" fill="#def2e9"/>')
        label(27, y+6, t, 16, weight)
        x = 98
        for count, color in zip((w, d, l), colors):
            width = count * 2.4
            parts.append(f'<rect x="{x:.1f}" y="{y-10}" width="{width:.1f}" height="20" fill="{color}"/>')
            x += width
        label(747, y+6, f"{w} / {d} / {l}", 16, weight, "end")
        label(872, y+6, points, 17, weight, "end")
    return "\n".join(parts + ["</g></svg>", ""])


if __name__ == "__main__":
    Path(__file__).with_name("docs").joinpath("temperature.svg").write_text(
        temperature_svg(load()), encoding="utf-8")
