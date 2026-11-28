"""Build the +8 degree case from the verified zero-incidence finite-volume mesh."""
from pathlib import Path
import argparse
import json
import re
import shutil
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "quality_25"
CASE = ROOT / "quality_25_aoa8"
PIVOT_X = 0.025  # metres, quarter chord
ANGLE = np.deg2rad(8.0)


def taper(distance, width):
    t = np.clip(distance / width, 0.0, 1.0)
    return 1.0 - t * t * (3.0 - 2.0 * t)


def point_file(case):
    data = (case / "constant/polyMesh/points").read_bytes()
    block = re.search(rb"\n(\d+)\n\(", data)
    if block is None or b"LSB;label=32;scalar=64" not in data[:block.start()]:
        raise ValueError("Expected binary OpenFOAM double-precision points")
    xyz = np.frombuffer(data, "<f8", 3 * int(block[1]), block.end()).reshape(-1, 3)
    return data[:block.end()], xyz, data[block.end() + xyz.nbytes:]


def rotated(xyz, angle):
    x, y, z = xyz.T
    dx = x - PIVOT_X
    # (+y) right-hand rotation: the upstream leading edge moves upward.
    # The half-angle form is also exactly the identity where angle is zero.
    c_minus_one = -2 * np.sin(angle / 2)**2
    sine = np.sin(angle)
    return np.column_stack((x + dx*c_minus_one + z*sine, y, z - dx*sine + z*c_minus_one))


def build():
    CASE.mkdir(exist_ok=False)
    poly = CASE / "constant/polyMesh"
    poly.mkdir(parents=True)
    for name in ("boundary", "faces", "owner", "neighbour"):
        shutil.copyfile(SOURCE / "constant/polyMesh" / name, poly / name)
    for name in ("0", "system"):
        shutil.copytree(SOURCE / name, CASE / name)
    (CASE / "hydrofoil.foam").touch()
    head, xyz, tail = point_file(SOURCE)
    x, y, z = xyz.T
    weight = (taper(-.012-x, .088) * taper(x-.115, .185)
              * taper(abs(z)-.018, .082) * taper(abs(y)-.110, .090))
    outer = (x == -.1) | (x == .3) | (abs(y) == .2) | (abs(z) == .1)
    weight[outer] = 0
    result = rotated(xyz, ANGLE * weight)
    assert np.array_equal(result[outer], xyz[outer])
    assert np.array_equal(result.min(0), xyz.min(0)) and np.array_equal(result.max(0), xyz.max(0))
    with (poly / "points").open("wb") as f:
        f.write(head)
        f.write(np.ascontiguousarray(result, dtype="<f8"))
        f.write(tail)
    print("Rotated mesh written.", len(xyz), "points;", outer.sum(), "fixed exterior nodes.", flush=True)


def export():
    from vtkmodules.util.numpy_support import vtk_to_numpy as values, numpy_to_vtk
    from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader, vtkXMLUnstructuredGridWriter, vtkXMLPUnstructuredGridReader
    from export_stack_visualization import read, write
    log = (CASE / "log.checkMesh").read_text()
    if "Mesh OK." not in log or "Failed " in log:
        raise ValueError("The case needs a successful full OpenFOAM check before export.")
    _, original, _ = point_file(SOURCE)
    _, final, _ = point_file(CASE)
    props = json.loads((SOURCE / "quality.json").read_text())
    levels = np.zeros(26, dtype=np.int64)
    seen = np.zeros(props["cells"], bool)
    stack_points = np.zeros(len(final), bool)
    (CASE / "pieces").mkdir(exist_ok=True)
    master = "hydrofoil.pvtu"
    for item in ET.parse(SOURCE / master).iterfind(".//Piece"):
        path = Path(item.attrib["Source"])
        piece = read(vtkXMLUnstructuredGridReader, SOURCE / path)
        point_ids = values(piece.GetPointData().GetGlobalIds())
        cell_ids = values(piece.GetCellData().GetGlobalIds())
        assert not seen[cell_ids].any() and len(np.unique(cell_ids)) == len(cell_ids)
        seen[cell_ids] = True
        assert np.array_equal(original[point_ids], values(piece.GetPoints().GetData()))
        layer = values(piece.GetCellData().GetArray("layer_index"))
        levels += np.bincount(layer, minlength=26)
        cells = piece.GetCells()
        vertices = values(cells.GetConnectivityArray())
        stack_entries = np.repeat(layer > 0, np.diff(values(cells.GetOffsetsArray())))
        stack_points[point_ids[vertices[stack_entries]]] = True
        piece.GetPoints().SetData(numpy_to_vtk(final[point_ids], deep=True))
        write(vtkXMLUnstructuredGridWriter, piece, CASE / path)
        restored = read(vtkXMLUnstructuredGridReader, CASE / path)
        assert np.array_equal(values(restored.GetPoints().GetData()), final[point_ids])
        assert np.array_equal(values(piece.GetCellTypes()), values(restored.GetCellTypes()))
        for getter in ("GetCells", "GetPolyhedronFaces", "GetPolyhedronFaceLocations"):
            left, right = getattr(piece, getter)(), getattr(restored, getter)()
            if left is None:
                assert right is None
                continue
            for arr in ("GetOffsetsArray", "GetConnectivityArray"):
                assert np.array_equal(values(getattr(left, arr)()), values(getattr(right, arr)()))
        for getter in ("GetCellData", "GetPointData"):
            left, right = getattr(piece, getter)(), getattr(restored, getter)()
            for i in range(left.GetNumberOfArrays()):
                arr = left.GetArray(i)
                assert np.array_equal(values(arr), values(right.GetArray(arr.GetName())))
    assert seen.all() and (levels[1:] > 0).all() and levels[1:].sum() == props["layer_cells"]
    error = abs(rotated(original[stack_points], ANGLE) - final[stack_points]).max()
    if error > 2e-15:
        raise ValueError(f"Layer stack displaced from rigid rotation by {error} m")
    shutil.copyfile(SOURCE / master, CASE / master)
    grid = read(vtkXMLPUnstructuredGridReader, CASE / master)
    assert grid.GetNumberOfCells() == len(seen)
    assert np.array_equal(grid.GetBounds(), np.array([final.min(0), final.max(0)]).T.ravel())
    print("Read back complete PVTU.", len(seen), "cells;", stack_points.sum(),
          "stack nodes; maximum rigid-rotation error", error, "m.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="export and verify PVTU after checkMesh")
    if parser.parse_args().export:
        export()
    else:
        build()
