"""Plot and export a 100 mm chord, 200 mm span NACA 0015 hydrofoil.

Run: python3 hydrofoil.py
Outputs: naca_0015.png, naca_0015.svg, and naca_0015.stl beside this script.
STL coordinates are in millimetres; select millimetres when importing.

Uses the original NACA four-digit thickness polynomial (finite trailing edge),
as documented in NASA TM 4741: https://www.pdas.com/refs/tm4741.pdf
The spanwise extrusion assumes a rectangular planform, without twist or sweep.
"""

import os
from pathlib import Path
import struct
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "hydrofoil-mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np


CHORD_MM = 100.0
SPAN_MM = 200.0
THICKNESS_RATIO = 0.15


def naca_0015(chord_mm=CHORD_MM, points=801):
    """Return chordwise positions and half-thicknesses, both in millimetres."""
    xi = (1 - np.cos(np.linspace(0, np.pi, points))) / 2
    half_thickness = 5 * THICKNESS_RATIO * chord_mm * (
        0.2969 * np.sqrt(xi)
        - 0.1260 * xi
        - 0.3516 * xi**2
        + 0.2843 * xi**3
        - 0.1015 * xi**4
    )
    return chord_mm * xi, half_thickness


def export_stl(destination, x, z, span_mm=SPAN_MM):
    """Write a closed binary STL with both tips and the trailing edge capped.

    Tip faces are triangulated in chordwise strips. The shared leading-edge
    vertex avoids zero-area triangles, and all face normals point outward.
    """
    points = len(x)
    # One closed outline: upper surface, then lower surface in reverse order.
    # The leading edge is represented once; the finite trailing edge has two
    # distinct vertices connected by the closing surface.
    outline_x = np.concatenate((x, x[:0:-1]))
    outline_z = np.concatenate((z, -z[:0:-1]))
    ring_size = len(outline_x)
    vertices = np.concatenate([
        np.column_stack((outline_x, np.full(ring_size, y), outline_z))
        for y in (-span_mm / 2, span_mm / 2)
    ]).astype(np.float32)
    faces = []
    for i in range(ring_size):
        j = (i + 1) % ring_size
        faces.extend(((i, j, j + ring_size), (i, j + ring_size, i + ring_size)))

    lower = np.concatenate(([0], np.arange(ring_size - 1, points - 1, -1)))
    for i in range(points - 1):
        cap_faces = [(i, i + 1, int(lower[i + 1]))]
        if i > 0:
            cap_faces.append((i, int(lower[i + 1]), int(lower[i])))
        for face in cap_faces:
            faces.append(tuple(reversed(face)))  # Negative-span tip, normal -y.
            faces.append(tuple(v + ring_size for v in face))  # Positive tip.

    triangles = vertices[np.asarray(faces)]
    normals = np.cross(triangles[:, 1] - triangles[:, 0],
                       triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    if not np.all(lengths > 0):
        raise ValueError("The STL contains degenerate triangles.")
    normals /= lengths[:, None]
    records = np.zeros(len(triangles), dtype=[
        ("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")
    ])
    records["normal"] = normals
    records["vertices"] = triangles
    header = b"NACA 0015 | units: mm | chord 100 | span 200 | original finite trailing edge"
    with Path(destination).open("wb") as handle:
        handle.write(header.ljust(80, b" "))
        handle.write(struct.pack("<I", len(triangles)))
        handle.write(records.tobytes())
    print(f"Saved {destination} ({len(triangles)} triangles; coordinates in mm)")


def main():
    x, z = naca_0015()
    imax = np.argmax(z)
    blue, ink, muted = "#1684a7", "#17334a", "#667789"
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "text.color": ink, "axes.labelcolor": ink,
        "axes.edgecolor": "#c4ced7", "xtick.color": muted,
        "ytick.color": muted, "axes.titleweight": "bold",
        "svg.fonttype": "none",
    })
    fig = plt.figure(figsize=(13, 9), facecolor="white")
    grid = fig.add_gridspec(
        2, 2, height_ratios=[1, 2.1], width_ratios=[1, 1.7],
        left=0.08, right=0.94, top=0.83, bottom=0.12,
        hspace=0.45, wspace=0.15,
    )
    fig.text(0.08, 0.95, "NACA 0015 hydrofoil", fontsize=25, weight="bold")
    fig.text(0.08, 0.91,
             "Chord 100 mm  ·  Span 200 mm  ·  Nominal maximum thickness 15 mm",
             fontsize=12, color=muted)

    # Side view: equal aspect preserves the actual thickness-to-chord ratio.
    ax = fig.add_subplot(grid[0, :])
    ax.fill_between(x, -z, z, color=blue, alpha=0.18)
    ax.plot(x, z, color=blue, lw=2)
    ax.plot(x, -z, color=blue, lw=2)
    ax.plot([CHORD_MM, CHORD_MM], [-z[-1], z[-1]], color=blue, lw=2)
    ax.axhline(0, color=muted, lw=0.8, ls=(0, (5, 4)))
    ax.annotate("", (x[imax], z[imax]), (x[imax], -z[imax]),
                arrowprops={"arrowstyle": "<->", "color": ink, "lw": 1.2})
    ax.text(x[imax] + 2, 1.5, "≈15 mm", va="bottom", fontsize=10)
    ax.text(0, 9, "Leading edge", fontsize=9, color=muted)
    ax.text(CHORD_MM, 3, "Trailing edge", ha="right", fontsize=9, color=muted)
    ax.set(xlim=(-2, 102), ylim=(-11, 13), xlabel="Chordwise position, x (mm)",
           ylabel="z (mm)", yticks=[-10, 0, 10])
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("01  Symmetric cross-section", loc="left", pad=12)
    ax.grid(alpha=0.15)
    ax.spines[["top", "right"]].set_visible(False)

    # Plan view: rectangular, constant-chord extrusion.
    plan = fig.add_subplot(grid[1, 0])
    plan.add_patch(Rectangle((0, -SPAN_MM / 2), CHORD_MM, SPAN_MM,
                            facecolor="#d5eaf1", edgecolor=blue, lw=1.8))
    plan.plot([0, CHORD_MM], [0, 0], color=muted, ls="--", lw=0.8)
    plan.annotate("", (0, -115), (CHORD_MM, -115),
                  arrowprops={"arrowstyle": "<->", "color": ink})
    plan.text(CHORD_MM / 2, -120, "100 mm chord", ha="center", va="top")
    plan.annotate("", (115, -SPAN_MM / 2), (115, SPAN_MM / 2),
                  arrowprops={"arrowstyle": "<->", "color": ink})
    plan.text(121, 0, "200 mm span", rotation=90, va="center")
    plan.text(50, 0, "Constant\ncross-section", ha="center", va="center",
              bbox={"facecolor": "#d5eaf1", "edgecolor": "none", "pad": 4})
    plan.set(xlim=(-18, 140), ylim=(-140, 115))
    plan.set_aspect("equal")
    plan.set_title("02  Plan view", loc="left", pad=10)
    plan.axis("off")

    # 3D view: x = chord, y = span, z = thickness. Equal physical axis scales.
    surface = fig.add_subplot(grid[1, 1], projection="3d")
    span = np.linspace(-SPAN_MM / 2, SPAN_MM / 2, 31)
    X, Y = np.meshgrid(x, span)
    Z = np.broadcast_to(z, X.shape)
    for sign in [1, -1]:
        surface.plot_surface(X, Y, sign * Z, color=blue, linewidth=0,
                             antialiased=True, rcount=31, ccount=250, shade=True)
    for tip in [-SPAN_MM / 2, SPAN_MM / 2]:
        outline = list(zip(x, np.full_like(x, tip), z))
        outline += list(zip(x[::-1], np.full_like(x, tip), -z[::-1]))
        surface.add_collection3d(Poly3DCollection(
            [outline], facecolor="#b8e0ec", edgecolor="#125a76", linewidth=0.8))
    surface.add_collection3d(Poly3DCollection([[
        (CHORD_MM, -SPAN_MM / 2, -z[-1]),
        (CHORD_MM, SPAN_MM / 2, -z[-1]),
        (CHORD_MM, SPAN_MM / 2, z[-1]),
        (CHORD_MM, -SPAN_MM / 2, z[-1]),
    ]], facecolor=blue))
    surface.set(xlim=(0, CHORD_MM), ylim=(-SPAN_MM / 2, SPAN_MM / 2),
                zlim=(-35, 35), xlabel="x · chord (mm)", ylabel="y · span (mm)",
                zlabel="z (mm)", xticks=[0, 50, 100],
                yticks=[-100, 0, 100], zticks=[-15, 0, 15])
    surface.set_box_aspect((CHORD_MM, SPAN_MM, 70))
    surface.set_proj_type("ortho")
    surface.view_init(elev=23, azim=-55)
    surface.set_title("03  Three-dimensional geometry", loc="left", pad=10)
    for axis in [surface.xaxis, surface.yaxis, surface.zaxis]:
        axis.pane.fill = False
        axis._axinfo["grid"]["color"] = (0.7, 0.76, 0.8, 0.25)
    surface.tick_params(labelsize=8, pad=1)
    surface.xaxis.get_ticklabels()[-1].set_horizontalalignment("right")
    surface.yaxis.get_ticklabels()[0].set_horizontalalignment("left")

    fig.text(0.08, 0.055,
             "Equal geometric scales · Rectangular planform · No sweep or twist",
             fontsize=9, color=muted)
    fig.text(0.08, 0.03,
             "Original NACA four-digit polynomial (NASA TM 4741); "
             f"finite trailing-edge thickness = {2 * z[-1]:.3f} mm.",
             fontsize=8, color=muted)
    output = Path(__file__).resolve().parent
    for extension in ("png", "svg"):
        destination = output / f"naca_0015.{extension}"
        fig.savefig(destination, dpi=200, facecolor="white")
        print(f"Saved {destination}")
    plt.close(fig)
    export_stl(output / "naca_0015.stl", x, z)
    print(f"Maximum thickness: {2 * z[imax]:.4f} mm at x = {x[imax]:.3f} mm")
    print(f"Chord: {CHORD_MM:g} mm; span: {SPAN_MM:g} mm")


if __name__ == "__main__":
    main()
