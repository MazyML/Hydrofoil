"""Add one spanwise half-cylinder to the upper side of the NACA 0015.

Run: python3 ribbed_hydrofoil.py
Outputs: naca_0015_ribbed.stl and naca_0015_ribbed.png (dimensions in mm).
The original foil files are retained. The rib's diameter joins two points on
the curved upper surface, so its circular cross-section tilts with that surface.
Its axis remains parallel to y, and the slightly submerged base fuses to the foil.
"""

from pathlib import Path
import struct

from hydrofoil import CHORD_MM, SPAN_MM, naca_0015, plt, Poly3DCollection
import numpy as np
from matplotlib.colors import to_rgb


RIB_RADIUS_MM = 2.0
# Seeded random placement is reproducible each time this script runs.
RIB_X_MM = round(float(np.random.default_rng(20261125).uniform(35, 65)), 1)
OUTPUT = Path(__file__).resolve().parent
STL_RECORD = np.dtype([
    ("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")
])


def cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def make_profile():
    x, z = naca_0015()
    # Solve for two surface points separated by precisely one rib diameter.
    lo, hi = 0.0, RIB_RADIUS_MM
    for _ in range(60):
        dx = (lo + hi) / 2
        ends = np.array([[RIB_X_MM - dx, np.interp(RIB_X_MM - dx, x, z)],
                         [RIB_X_MM + dx, np.interp(RIB_X_MM + dx, x, z)]])
        if np.linalg.norm(ends[1] - ends[0]) > 2 * RIB_RADIUS_MM:
            hi = dx
        else:
            lo = dx
    center = ends.mean(axis=0)
    tangent = (ends[1] - ends[0]) / (2 * RIB_RADIUS_MM)
    outward = np.array([-tangent[1], tangent[0]])
    theta = np.linspace(np.pi, 0, 181)
    arc = center + RIB_RADIUS_MM * (
        np.cos(theta)[:, None] * tangent + np.sin(theta)[:, None] * outward)
    arc[[0, -1]] = ends
    left, right = x < ends[0, 0], x > ends[1, 0]
    upper = np.vstack((np.column_stack((x[left], z[left])), arc,
                       np.column_stack((x[right], z[right]))))
    lower = np.column_stack((x[:0:-1], -z[:0:-1]))
    outline = np.vstack((upper, lower))
    assert np.allclose(np.linalg.norm(arc - center, axis=1), RIB_RADIUS_MM)
    assert np.all(arc[:, 1] >= np.interp(arc[:, 0], x, z) - 1e-10)
    assert np.allclose(outline[len(upper):], lower)
    return outline, upper, arc, center, x, z


def triangulate_outline(outline):
    """Ear-clip this clockwise simple polygon, including the rib shoulders."""
    if np.sum(cross2(outline, np.roll(outline, -1, axis=0))) >= 0:
        raise ValueError("Expected a clockwise outline in the x-z plane.")
    remaining = list(range(len(outline)))
    triangles = []
    tolerance = 1e-12
    while len(remaining) > 3:
        polygon = outline[remaining]
        for j in range(len(remaining)):
            a, b, c = polygon[j - 1], polygon[j], polygon[(j + 1) % len(polygon)]
            if cross2(b - a, c - b) >= -tolerance:
                continue
            candidates = np.ones(len(polygon), dtype=bool)
            candidates[[(j - 1) % len(polygon), j, (j + 1) % len(polygon)]] = False
            q = polygon[candidates]
            inside = ((cross2(b - a, q - a) <= tolerance)
                      & (cross2(c - b, q - b) <= tolerance)
                      & (cross2(a - c, q - c) <= tolerance))
            if np.any(inside):
                continue
            triangles.append((remaining[j - 1], remaining[j],
                              remaining[(j + 1) % len(remaining)]))
            remaining.pop(j)
            break
        else:
            raise ValueError("Could not triangulate the profile.")
    triangles.append(tuple(remaining))
    return np.asarray(triangles)


def export_mesh(outline, cap_faces):
    n = len(outline)
    vertices = np.vstack([
        np.column_stack((outline[:, 0], np.full(n, y), outline[:, 1]))
        for y in (-SPAN_MM / 2, SPAN_MM / 2)
    ]).astype(np.float32)
    sides = []
    for i in range(n):
        j = (i + 1) % n
        sides.extend(((i, j, n + j), (i, n + j, n + i)))
    faces = np.vstack((sides, cap_faces[:, ::-1], cap_faces + n))
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0],
                       triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    assert np.all(lengths > 0)
    records = np.zeros(len(faces), dtype=STL_RECORD)
    records["normal"] = normals / lengths[:, None]
    records["vertices"] = triangles
    path = OUTPUT / "naca_0015_ribbed.stl"
    header = f"NACA 0015; mm; upper rib R={RIB_RADIUS_MM:g}; x={RIB_X_MM:g}; span={SPAN_MM:g}"
    with path.open("wb") as handle:
        handle.write(header.encode("ascii").ljust(80, b" "))
        handle.write(struct.pack("<I", len(faces)))
        handle.write(records.tobytes())
    return path


def verify_mesh(path, outline):
    """Check the serialized STL's topology, orientation and enclosed volume."""
    with path.open("rb") as handle:
        handle.read(80)
        count, = struct.unpack("<I", handle.read(4))
        records = np.fromfile(handle, dtype=STL_RECORD, count=count)
    assert path.stat().st_size == 84 + 50 * count
    tri = records["vertices"].astype(np.float64)
    vertices, inverse = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    unique_edges, index, counts = np.unique(np.sort(edges, axis=1), axis=0,
                                          return_inverse=True, return_counts=True)
    assert np.all(counts == 2), "Non-manifold or open edges"
    assert np.all(np.bincount(index, weights=np.where(edges[:, 0] < edges[:, 1], 1, -1)) == 0)
    assert len(vertices) - len(unique_edges) + len(faces) == 2
    adjacency = [set() for _ in vertices]
    for a, b in unique_edges:
        adjacency[a].add(b)
        adjacency[b].add(a)
    seen, pending = {0}, [0]
    while pending:
        for vertex in adjacency[pending.pop()]:
            if vertex not in seen:
                seen.add(vertex)
                pending.append(vertex)
    assert len(seen) == len(vertices), "Disconnected mesh"
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    assert np.all(np.einsum("ij,ij->i", normals, records["normal"]) > 0)
    volume = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6
    area = -np.sum(cross2(outline, np.roll(outline, -1, axis=0))) / 2
    assert volume > 0 and np.isclose(volume, area * SPAN_MM, rtol=1e-6)
    assert np.allclose(np.ptp(vertices, axis=0)[:2], [CHORD_MM, SPAN_MM])
    print(f"Verified: one watertight solid, outward normals, {count} triangles.")
    print(f"Dimensions: {np.ptp(vertices, axis=0)} mm; volume: {volume:.3f} mm^3")


def preview(outline, upper, arc, center, x, z, caps):
    blue, orange, ink = "#1684a7", "#e79935", "#17334a"
    fig = plt.figure(figsize=(12, 8), facecolor="white")
    fig.text(0.07, 0.94, "NACA 0015 · spanwise rib", fontsize=23, weight="bold", color=ink)
    fig.text(0.07, 0.895,
             f"Upper side only · Rib radius {RIB_RADIUS_MM:g} mm · "
             f"Position x = {RIB_X_MM:g} mm · Length {SPAN_MM:g} mm", color=ink)
    ax = fig.add_axes((0.1, 0.63, 0.8, 0.21))
    ax.fill(outline[:, 0], outline[:, 1], color="#d5eaf1")
    ax.plot(upper[:, 0], upper[:, 1], color=blue, lw=1.8)
    ax.plot(x, -z, color=blue, lw=1.8)
    ax.fill(arc[:, 0], arc[:, 1], color=orange)
    ax.plot(x, z, color=blue, lw=0.7, ls="--")
    ax.axhline(0, color="#9baab5", lw=0.7, ls="--")
    ax.annotate(f"R{RIB_RADIUS_MM:g} mm half-round rib",
                xy=arc[len(arc) // 2], xytext=(62, 13), fontsize=10, color=ink,
                arrowprops={"arrowstyle": "->", "color": ink})
    ax.set(xlim=(-2, 102), ylim=(-11, 16), xlabel="x · chord (mm)", ylabel="z (mm)")
    ax.set_aspect("equal")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.15)

    view = fig.add_axes((0.09, 0.07, 0.82, 0.49), projection="3d")
    # Render the actual STL as one collection so all faces share depth sorting.
    records = np.fromfile(OUTPUT / "naca_0015_ribbed.stl", dtype=STL_RECORD, offset=84)
    triangles = records["vertices"].astype(float)
    colors = np.tile(to_rgb(blue), (len(triangles), 1))
    tips = np.ptp(triangles[:, :, 1], axis=1) == 0
    colors[tips] = to_rgb("#b8e0ec")
    radii = np.linalg.norm(triangles[:, :, [0, 2]] - center, axis=2)
    rib_faces = np.all(np.abs(radii - RIB_RADIUS_MM) < 1e-4, axis=1) & ~tips
    colors[rib_faces] = to_rgb(orange)
    light = np.array([-0.3, -0.5, 1.0])
    light /= np.linalg.norm(light)
    brightness = 0.65 + 0.35 * np.maximum(records["normal"] @ light, 0)
    colors *= brightness[:, None]
    view.add_collection3d(Poly3DCollection(triangles, facecolors=colors,
                                           edgecolors="none", linewidths=0))
    view.set(xlim=(0, 100), ylim=(-100, 100), zlim=(-30, 30),
             xlabel="x · chord (mm)", ylabel="y · span (mm)", zlabel="z (mm)",
             xticks=[0, 50, 100], yticks=[-100, 0, 100], zticks=[-15, 0, 15])
    view.set_box_aspect((100, 200, 60))
    view.set_proj_type("ortho")
    view.view_init(elev=29, azim=-58)
    view.tick_params(labelsize=8, pad=1)
    view.xaxis.get_ticklabels()[-1].set_horizontalalignment("right")
    view.yaxis.get_ticklabels()[0].set_horizontalalignment("left")
    for axis in (view.xaxis, view.yaxis, view.zaxis):
        axis.pane.fill = False
        axis._axinfo["grid"]["color"] = (0.7, 0.76, 0.8, 0.25)
    fig.text(0.07, 0.025, "100 mm chord × 200 mm span · One fused solid · Dimensions in mm",
             fontsize=10, color=ink)
    fig.savefig(OUTPUT / "naca_0015_ribbed.png", dpi=180, facecolor="white")
    plt.close(fig)


def main():
    outline, upper, arc, center, x, z = make_profile()
    caps = triangulate_outline(outline)
    path = export_mesh(outline, caps)
    verify_mesh(path, outline)
    preview(outline, upper, arc, center, x, z, caps)
    print(f"Saved {path}")
    print(f"Rib axis: x={center[0]:.4f}, z={center[1]:.4f} mm; y=-100 to 100 mm")


if __name__ == "__main__":
    main()
