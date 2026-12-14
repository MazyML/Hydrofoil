"""Create 45 separately named, downstream-facing patches on the rib surface.

Run: python3 inlet_patches.py
Coordinates are millimetres. Each circle is projected from the local tangent
plane along the surface normal at its center onto the downstream flank. This imprints
boundary regions without adding bores, a plenum, or internal supply passages.
"""

import csv
import json
from pathlib import Path
import struct
import zipfile

import numpy as np
from scipy.spatial import Delaunay

from hydrofoil import CHORD_MM, SPAN_MM, plt, Poly3DCollection
from matplotlib.colors import to_rgb
from ribbed_hydrofoil import (
    RIB_RADIUS_MM, RIB_X_MM, STL_RECORD, cross2, make_profile, triangulate_outline,
)


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "naca_0015_45_inlets"
COUNT = 45
DIAMETER_MM = 1.0
CENTER_HEIGHT_MM = 0.6  # Above the rib axis, on its downstream flank.
ANGLE = np.arcsin(CENTER_HEIGHT_MM / RIB_RADIUS_MM)
NORMAL = np.array([np.cos(ANGLE), 0., np.sin(ANGLE)])
TANGENT = np.array([-np.sin(ANGLE), 0., np.cos(ANGLE)])
RIM_POINTS = 96
Y_CENTERS = -SPAN_MM / 2 + (np.arange(COUNT) + 0.5) * SPAN_MM / COUNT
Y_GRID = np.linspace(-SPAN_MM / 2, SPAN_MM / 2, 401)
HALF_BAND = DIAMETER_MM / 2 + 0.035
HEIGHT_GRID = np.linspace(-HALF_BAND, HALF_BAND, 23)


def rib_offsets(h):
    """Map tangent-plane heights to x,z offsets from the rib axis."""
    radial = np.sqrt(RIB_RADIUS_MM**2 - h**2)
    return radial[:, None] * NORMAL[[0, 2]] + h[:, None] * TANGENT[[0, 2]]


def band_mesh():
    """Triangulate in the tangent plane with explicit circular interfaces."""
    y, h = np.meshgrid(Y_GRID, HEIGHT_GRID)
    background = np.column_stack((y.ravel(), h.ravel()))
    nearest = np.argmin(abs(background[:, 0, None] - Y_CENTERS), axis=1)
    distance = np.hypot(background[:, 0] - Y_CENTERS[nearest],
                        background[:, 1])
    chunks = [background[distance > DIAMETER_MM / 2 + 0.025]]
    size = len(chunks[0])
    rims = []
    for center_y in Y_CENTERS:
        chunks.append(np.array([[center_y, 0.]]))
        size += 1
        for ring in range(1, 5):
            n = RIM_POINTS * ring // 4
            phi = np.arange(n) * 2 * np.pi / n
            radius = DIAMETER_MM / 2 * ring / 4
            coords = np.column_stack((center_y + radius * np.cos(phi),
                                      radius * np.sin(phi)))
            if ring == 4:
                rims.append(np.arange(size, size + n))
            chunks.append(coords)
            size += n
    points = np.vstack(chunks)
    mesh = Delaunay(points)
    assert len(mesh.coplanar) == 0, "Omitted triangulation vertices"
    faces = mesh.simplices.copy()
    p = points[faces]
    clockwise = cross2(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) < 0
    faces[clockwise] = faces[clockwise][:, ::-1]
    centroid = points[faces].mean(axis=1)
    nearest = np.argmin(abs(centroid[:, 0, None] - Y_CENTERS), axis=1)
    distance = np.hypot(centroid[:, 0] - Y_CENTERS[nearest],
                        centroid[:, 1])
    labels = np.where(distance < DIAMETER_MM / 2, nearest + 1, 0)

    # Verify all 96 segments of every inlet perimeter are actual mesh edges.
    edge_regions = {}
    for face, label in zip(faces, labels):
        for a, b in zip(face, np.roll(face, -1)):
            edge_regions.setdefault(tuple(sorted((int(a), int(b)))), []).append(int(label))
    for inlet, rim in enumerate(rims, 1):
        for a, b in zip(rim, np.roll(rim, -1)):
            assert sorted(edge_regions.get(tuple(sorted((int(a), int(b)))), [])) == [0, inlet]
        patch = points[faces[labels == inlet]]
        projected_area = cross2(patch[:, 1] - patch[:, 0],
                                patch[:, 2] - patch[:, 0]).sum() / 2
        assert np.isclose(projected_area, np.pi * (DIAMETER_MM / 2)**2, rtol=0.001)
    return points, faces, labels


def build_mesh():
    outline, upper, arc, center, x, z = make_profile()
    theta = np.arctan2(arc[:, 1] - center[1], arc[:, 0] - center[0])
    low_angle, high_angle = ANGLE + np.arcsin(HEIGHT_GRID[[0, -1]] / RIB_RADIUS_MM)
    assert theta[-1] < low_angle < high_angle < np.pi / 2
    band_arc = center + rib_offsets(HEIGHT_GRID[::-1])
    before, after = arc[theta > high_angle], arc[theta < low_angle]
    modified_arc = np.vstack((before, band_arc, after))
    arc_start = int(np.flatnonzero(np.all(upper == arc[0], axis=1))[0])
    arc_end = arc_start + len(arc)
    modified_upper = np.vstack((upper[:arc_start], modified_arc, upper[arc_end:]))
    outline = np.vstack((modified_upper, outline[len(upper):]))
    band_start = arc_start + len(before)
    band_end = band_start + len(band_arc) - 1
    caps = triangulate_outline(outline)

    # All surfaces use one shared vertex pool at the exported float32 precision.
    vertices, lookup, faces, groups = [], {}, [], []

    def vertex(coord):
        key = tuple(np.asarray(coord, dtype=np.float32))
        if key not in lookup:
            lookup[key] = len(vertices)
            vertices.append(key)
        return lookup[key]

    def face(indices, group=0):
        faces.append(indices)
        groups.append(group)

    edge_vertices = []
    edge_y = []
    for i, (xp, zp) in enumerate(outline):
        ys = Y_GRID if i in (band_start, band_end) else Y_GRID[[0, -1]]
        edge_y.append(ys)
        edge_vertices.append([vertex((xp, yp, zp)) for yp in ys])

    for i in range(len(outline)):
        if band_start <= i < band_end:
            continue  # Replaced by the conforming inlet-band triangulation.
        j = (i + 1) % len(outline)
        a, b = edge_vertices[i], edge_vertices[j]
        ya, yb = edge_y[i], edge_y[j]
        ia = ib = 0
        # Connect strips with different edge subdivisions without hanging nodes.
        while ia < len(a) - 1 or ib < len(b) - 1:
            next_a = ya[ia + 1] if ia + 1 < len(a) else np.inf
            next_b = yb[ib + 1] if ib + 1 < len(b) else np.inf
            if next_b <= next_a:
                face((a[ia], b[ib], b[ib + 1]))
                ib += 1
            else:
                face((a[ia], b[ib], a[ia + 1]))
                ia += 1
    for cap in caps:
        face(tuple(edge_vertices[i][0] for i in cap[::-1]))
        face(tuple(edge_vertices[i][-1] for i in cap))

    points, band_faces, labels = band_mesh()
    xz = center + rib_offsets(points[:, 1])
    band_ids = np.array([vertex(p) for p in np.column_stack((xz[:, 0], points[:, 0], xz[:, 1]))])
    for triangle, label in zip(band_ids[band_faces], labels):
        face(tuple(triangle), int(label))
    return np.asarray(vertices, dtype=np.float32), np.asarray(faces), np.asarray(groups), center, outline


def normals_for(triangles):
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    assert np.all(lengths > 0), "Degenerate triangle"
    return normals / lengths[:, None]


def write_binary(path, triangles, name):
    records = np.zeros(len(triangles), dtype=STL_RECORD)
    records["normal"] = normals_for(triangles)
    records["vertices"] = triangles
    with path.open("wb") as handle:
        handle.write(f"{name}; coordinates in mm".encode("ascii")[:80].ljust(80, b" "))
        handle.write(struct.pack("<I", len(records)))
        handle.write(records.tobytes())


def region_name(group):
    return "hydrofoil_wall" if group == 0 else f"air_inlet_{group:03d}"


def write_files(vertices, faces, groups):
    OUT.mkdir(exist_ok=True)
    (OUT / "individual_inlets").mkdir(exist_ok=True)
    triangles = vertices[faces]
    write_binary(OUT / "complete_surface.stl", triangles, "NACA 0015 with 45 inlet regions")
    write_binary(OUT / "hydrofoil_wall.stl", triangles[groups == 0], "hydrofoil_wall")
    write_binary(OUT / "air_inlets.stl", triangles[groups > 0], "45 air inlet patches")
    for group in range(1, COUNT + 1):
        name = region_name(group)
        write_binary(OUT / "individual_inlets" / f"{name}.stl", triangles[groups == group], name)
    normals = normals_for(triangles)
    with (OUT / "named_regions.stl").open("w") as handle:
        for group in range(COUNT + 1):
            name = region_name(group)
            handle.write(f"solid {name}\n")
            for i in np.flatnonzero(groups == group):
                handle.write("  facet normal " + " ".join(f"{v:.9g}" for v in normals[i]) + "\n")
                handle.write("    outer loop\n")
                for coord in triangles[i]:
                    handle.write("      vertex " + " ".join(f"{v:.9g}" for v in coord) + "\n")
                handle.write("    endloop\n  endfacet\n")
            handle.write(f"endsolid {name}\n")
    # Surface mesh with explicit physical region names; this is not a volume mesh.
    with (OUT / "named_regions.msh").open("w") as handle:
        handle.write('$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n46\n')
        for group in range(COUNT + 1):
            handle.write(f'2 {group + 1} "{region_name(group)}"\n')
        handle.write(f'$EndPhysicalNames\n$Nodes\n{len(vertices)}\n')
        for i, coord in enumerate(vertices, 1):
            handle.write(f'{i} ' + ' '.join(f'{v:.9g}' for v in coord) + '\n')
        handle.write(f'$EndNodes\n$Elements\n{len(faces)}\n')
        for i, (triangle, group) in enumerate(zip(faces, groups), 1):
            handle.write(f'{i} 2 2 {group + 1} {group + 1} '
                         + ' '.join(str(v + 1) for v in triangle) + '\n')
        handle.write('$EndElements\n')


def verify_files(groups, center):
    """Validate actual STL output and the shared wall/inlet interface edges."""
    records = np.fromfile(OUT / "complete_surface.stl", dtype=STL_RECORD, offset=84)
    triangles = records["vertices"].astype(float)
    vertices, inverse = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    directed = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edge_groups = np.tile(groups, 3)
    edges, index, counts = np.unique(np.sort(directed, axis=1), axis=0,
                                     return_inverse=True, return_counts=True)
    assert np.all(counts == 2), f"Open/non-manifold edges: {np.sum(counts != 2)}"
    balance = np.bincount(index, weights=np.where(directed[:, 0] < directed[:, 1], 1, -1))
    assert np.all(balance == 0), "Inconsistent winding"
    assert len(vertices) - len(edges) + len(faces) == 2
    assert np.allclose(np.ptp(vertices, axis=0)[:2], [CHORD_MM, SPAN_MM])
    # Verify one connected component via a union-find on the vertex graph.
    parent = np.arange(len(vertices))
    def root(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v
    for a, b in edges:
        parent[root(a)] = root(b)
    assert len({root(i) for i in range(len(vertices))}) == 1
    normals = normals_for(triangles)
    assert np.all(np.einsum("ij,ij->i", normals, records["normal"]) > 0.999)
    assert np.all(normals[groups > 0, 0] > 0), "Inlets must face downstream (+x)"
    volume = np.einsum("ij,ij->i", triangles[:, 0],
                       np.cross(triangles[:, 1], triangles[:, 2])).sum() / 6
    assert volume > 0

    ordered = edge_groups[np.argsort(index, kind="stable")].reshape(-1, 2)
    interfaces = ordered[:, 0] != ordered[:, 1]
    assert np.all(np.min(ordered[interfaces], axis=1) == 0)
    report = []
    for group, center_y in enumerate(Y_CENTERS, 1):
        seam = edges[interfaces & np.any(ordered == group, axis=1)]
        assert len(seam) == RIM_POINTS
        ids, degrees = np.unique(seam, return_counts=True)
        assert len(ids) == RIM_POINTS and np.all(degrees == 2)
        rim = vertices[ids]
        radius = np.hypot(rim[:, 1] - center_y, (rim - [center[0], center_y, center[1]]) @ TANGENT)
        assert np.allclose(radius, DIAMETER_MM / 2, atol=6e-6, rtol=0)
        patch_tri = triangles[groups == group]
        patch_cross = np.cross(patch_tri[:, 1] - patch_tri[:, 0],
                               patch_tri[:, 2] - patch_tri[:, 0])
        projected_area = patch_cross.sum(axis=0) @ NORMAL / 2
        curved_area = np.linalg.norm(patch_cross, axis=1).sum() / 2
        assert np.isclose(projected_area, np.pi * (DIAMETER_MM / 2)**2, rtol=0.001)
        on_rib = np.linalg.norm(patch_tri[:, :, [0, 2]] - center, axis=2)
        assert np.allclose(on_rib, RIB_RADIUS_MM, atol=5e-6, rtol=0)
        individual = np.fromfile(OUT / "individual_inlets" / f"{region_name(group)}.stl",
                                 dtype=STL_RECORD, offset=84)["vertices"]
        assert np.array_equal(individual, records["vertices"][groups == group])
        report.append({"name": region_name(group), "diameter_mm": DIAMETER_MM,
                       "center_x_mm": float(center[0] + np.sqrt(RIB_RADIUS_MM**2 - CENTER_HEIGHT_MM**2)),
                       "center_y_mm": float(center_y),
                       "center_z_mm": float(center[1] + CENTER_HEIGHT_MM),
                       "projected_area_mm2": float(projected_area),
                       "curved_area_mm2": float(curved_area),
                       "triangles": len(patch_tri)})
    wall = np.fromfile(OUT / "hydrofoil_wall.stl", dtype=STL_RECORD, offset=84)["vertices"]
    inlets = np.fromfile(OUT / "air_inlets.stl", dtype=STL_RECORD, offset=84)["vertices"]
    assert np.array_equal(wall, records["vertices"][groups == 0])
    assert np.array_equal(inlets, records["vertices"][groups > 0])
    assert len(wall) + len(inlets) == len(triangles)
    assert abs(Y_CENTERS[0]) + DIAMETER_MM / 2 < SPAN_MM / 2
    print(f"Verified: 45 inlet regions, 96 shared rim edges each, one closed manifold surface.")
    print(f"Triangles: {len(triangles)}; vertices: {len(vertices)}; volume: {volume:.3f} mm^3")
    return records, report, {"triangles": len(triangles), "vertices": len(vertices),
                             "enclosed_volume_mm3": float(volume), "watertight": True}


def write_metadata(report, verification):
    metadata = {
        "units": "mm", "chord_mm": CHORD_MM, "span_mm": SPAN_MM,
        "rib_radius_mm": RIB_RADIUS_MM, "rib_x_mm": RIB_X_MM,
        "inlet_count": COUNT, "inlet_diameter_mm": DIAMETER_MM,
        "center_height_above_rib_axis_mm": CENTER_HEIGHT_MM,
        "diameter_definition": "Circle in the tangent plane at the patch center",
        "projection_axis": NORMAL.tolist(),
        "center_spacing_mm": SPAN_MM / COUNT,
        "first_and_last_center_y_mm": [float(Y_CENTERS[0]), float(Y_CENTERS[-1])],
        "end_clearance_to_patch_rim_mm": SPAN_MM / (2 * COUNT) - DIAMETER_MM / 2,
        "orientation": "trailing-edge side, local surface normal",
        "geometry_type": "Conforming surface boundary regions; no internal ducts",
        "verification": verification, "inlets": report,
    }
    (OUT / "geometry.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with (OUT / "inlet_centers.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    (OUT / "README.txt").write_text(
        "NACA 0015: 45 downstream air inlet patches\n\n"
        "All coordinates are in MILLIMETRES. Scale coordinates by 0.001 if your\n"
        "simulation uses metres. Chord = 100 mm; span = 200 mm.\n\n"
        "Geometry\n"
        f"- Upper rib: radius {RIB_RADIUS_MM:g} mm, axis x = {RIB_X_MM:g} mm, full 200 mm span.\n"
        "- 45 non-overlapping patches on the trailing-edge (+x) side.\n"
        f"- Diameter {DIAMETER_MM:g} mm is measured in the tangent plane at each center.\n"
        "  The circular outlines are projected onto the curved cylindrical wall.\n"
        "  Surface areas therefore exceed the projected circular areas.\n"
        f"- Centers are {CENTER_HEIGHT_MM:g} mm above the rib axis and spaced {SPAN_MM / COUNT:.6f} mm apart.\n"
        "- First/last center y = -97.777778 / +97.777778 mm.\n"
        f"- End clearance from the circular patch rim = {metadata['end_clearance_to_patch_rim_mm']:.6f} mm.\n"
        "- Patches partition the existing outer surface. No bores or supply\n"
        "  passages are modeled; inlet velocity, gas fraction and flow rate\n"
        "  remain to be assigned in the future CFD setup. Local surface normals\n"
        "  vary with curvature.\n\n"
        "Files and boundary assignment\n"
        "- named_regions.stl: ASCII STL with 46 solid names: hydrofoil_wall and\n"
        "  air_inlet_001 through air_inlet_045. Region-name support depends on\n"
        "  the importer.\n"
        "- named_regions.msh: Gmsh 2.2 surface triangles with physical names.\n"
        "  This is a surface mesh, not a fluid-domain volume mesh.\n"
        "- hydrofoil_wall.stl + air_inlets.stl: complementary wall/inlet surfaces\n"
        "  for a single shared air-inlet boundary condition.\n"
        "- individual_inlets/: 45 inlet STL files for separate conditions.\n"
        "- complete_surface.stl: closed binary STL for geometry preview. It\n"
        "  does not preserve the inlet labels.\n"
        "- inlet_centers.csv / geometry.json: positions, areas and checks.\n\n"
        "Use ONE representation when importing. For example, import the named\n"
        "regions, or import the wall plus inlet surfaces. Do not overlay the\n"
        "complete surface with the wall/inlet files: that duplicates faces.\n"
        "The complete wall-plus-inlet assembly is watertight. Separate boundary\n"
        "patch files are intentionally open surface regions.\n"
    )


def preview(records, groups, report, center):
    fig = plt.figure(figsize=(14, 9), facecolor="white")
    ink, blue, orange = "#17334a", "#1684a7", "#ffae39"
    fig.text(0.055, 0.95, "45 downstream air inlet patches", fontsize=24, weight="bold", color=ink)
    fig.text(0.055, 0.907,
             f"Ø{DIAMETER_MM:g} mm · 4.44 mm pitch · Trailing-edge side · Rib radius {RIB_RADIUS_MM:g} mm", color=ink, fontsize=12)
    view = fig.add_axes((0.02, 0.16, 0.61, 0.70), projection="3d")
    tri = records["vertices"].astype(float)
    colors = np.tile(to_rgb(blue), (len(tri), 1))
    colors[groups > 0] = to_rgb(orange)
    light = np.array([0.35, -0.45, 1.0])
    light /= np.linalg.norm(light)
    brightness = 0.68 + 0.32 * np.maximum(records["normal"] @ light, 0)
    colors *= brightness[:, None]
    view.add_collection3d(Poly3DCollection(tri, facecolors=colors, edgecolors="none", linewidths=0))
    view.set(xlim=(0, 100), ylim=(-100, 100), zlim=(-20, 25),
             xlabel="x · chord (mm)", ylabel="y · span (mm)", zlabel="z (mm)",
             xticks=[0, 50, 100], yticks=[-100, 0, 100], zticks=[0, 15])
    view.set_box_aspect((100, 200, 45))
    view.set_proj_type("ortho")
    view.view_init(elev=32, azim=-38)
    view.tick_params(labelsize=8, pad=1)
    view.xaxis.get_ticklabels()[-1].set_horizontalalignment("right")
    view.yaxis.get_ticklabels()[0].set_horizontalalignment("left")
    for axis in (view.xaxis, view.yaxis, view.zaxis):
        axis.pane.fill = False
        axis._axinfo["grid"]["color"] = (0.7, 0.76, 0.8, 0.2)

    detail = fig.add_axes((0.68, 0.39, 0.28, 0.36))
    phi = np.linspace(0, 2 * np.pi, RIM_POINTS + 1)
    for group in (22, 23, 24):
        row = report[group - 1]
        yp = row["center_y_mm"] + DIAMETER_MM / 2 * np.cos(phi)
        zp = DIAMETER_MM / 2 * np.sin(phi)
        detail.fill(yp, zp, color=orange, ec=ink, lw=0.8)
        detail.text(row["center_y_mm"], -1.45,
                    f"{group:03d}", ha="center", fontsize=9, color=ink)
    detail.set_facecolor("#d5eaf1")
    detail.set(xlim=(-6.3, 6.3), ylim=(-1.8, 1.4),
               xlabel="y · span (mm)", ylabel="Tangent (mm)")
    detail.set_aspect("equal")
    detail.set_title("Patch detail · tangent plane", fontsize=11, color=ink, pad=12)
    detail.grid(alpha=0.12)
    fig.text(0.69, 0.32, "Orange = air inlet regions\nBlue = hydrofoil wall\n\n"
             f"45 separate patches\n{SPAN_MM / (2 * COUNT) - DIAMETER_MM / 2:.2f} mm clearance at each span end", fontsize=11,
             linespacing=1.65, color=ink)
    fig.text(0.055, 0.065,
             "Circular outlines are projected onto the curved rib; wall and inlets share matching edges.",
             fontsize=10, color=ink)
    fig.savefig(OUT / "preview.png", dpi=180, facecolor="white")
    plt.close(fig)


def main():
    vertices, faces, groups, center, outline = build_mesh()
    write_files(vertices, faces, groups)
    records, report, verification = verify_files(groups, center)
    write_metadata(report, verification)
    preview(records, groups, report, center)
    archive = ROOT / "naca_0015_45_inlets.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as package:
        for path in sorted(OUT.rglob("*")):
            if path.is_file():
                package.write(path, arcname=str(path.relative_to(ROOT)))
    print(f"Saved {archive}")
    print(f"Patch centers: x={report[0]['center_x_mm']:.6f}, "
          f"z={report[0]['center_z_mm']:.6f} mm; pitch={SPAN_MM / COUNT:.6f} mm")


if __name__ == "__main__":
    main()
