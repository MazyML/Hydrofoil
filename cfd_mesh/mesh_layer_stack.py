"""Extend the saved hydrofoil layer, with dimensions in millimetres."""
import argparse
import ctypes
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import gmsh
import meshio
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import root
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from mesh_quad_surface import load_geometry, end_outline, overlap_count
from mesh_first_layer import HERE, layer_faces, face_geometry, dot, norm, summary


class Panel:
    def __init__(self, points):
        s = np.r_[0., np.cumsum(norm(np.diff(points, axis=0)))]
        self.length = s[-1]
        self.curve = CubicSpline(s, points)
        self.samples = np.linspace(0, self.length, max(4, int(self.length / .025)))
        self.tree = cKDTree(self.curve(self.samples))

    def at(self, s, height):
        s = np.asarray(s)
        clipped = np.clip(s, 0, self.length)
        tangent = self.curve(clipped, 1)
        tangent /= norm(tangent)[..., None]
        normal = np.stack((-tangent[..., 1], tangent[..., 0]), axis=-1)
        return self.curve(clipped) + height * normal + (s-clipped)[..., None]*tangent

    def parameter(self, x):
        s = self.samples[self.tree.query(x)[1]]
        for _ in range(4):
            derivative = self.curve(s, 1)
            s = np.clip(s-dot(self.curve(s)-x, derivative)/dot(derivative, derivative), 0, self.length)
        return s


class ParallelFronts:
    def __init__(self, points, blocks, geometry, archive):
        original, _ = load_geometry(archive)
        outline = end_outline(original)[:, [0, 2]]
        direction = np.roll(outline, -1, axis=0)-outline
        direction /= norm(direction)[:, None]
        a, b, u, l = np.flatnonzero(dot(direction, np.roll(direction, 1, axis=0)) < np.cos(np.pi/4))
        self.junctions = outline[[a, b]]
        center = self.junctions.mean(0)
        diameter = outline[b]-outline[a]
        angle = np.arctan2(-diameter[1], -diameter[0])-np.linspace(0, np.pi, 257)
        arc = center + norm(diameter)/2*np.column_stack((np.cos(angle), np.sin(angle)))
        self.panels = [Panel(p) for p in (outline[:a+1], arc, outline[b:u+1], outline[u:l+1],
                                           np.vstack((outline[l:], outline[0])))]
        groups = [[54], list(range(9, 54))+[55, 56], [57], [58], [59]]
        self.points = points
        self.members = []
        self.parameters = []
        for panel, group in zip(self.panels, groups):
            ids = np.unique(np.concatenate([f[np.isin(g, group)].ravel() for f, g in zip(blocks, geometry)]))
            self.members.append(ids)
            self.parameters.append(panel.parameter(points[ids][:, [0, 2]]))
        self.boundary = np.unique(np.concatenate(self.members))
        self.inner = np.setdiff1d(np.arange(len(points)), self.boundary)
        # Positive graph weights extend the perimeter displacement over the planar tips.
        edges = []
        for f, g in zip(blocks, geometry):
            cap = f[np.isin(g, [60, 61])]
            edges.extend([np.column_stack((v, w)) for v, w in zip(cap.T, np.roll(cap, -1, axis=1).T)])
        edges = np.unique(np.sort(np.vstack(edges), axis=1), axis=0)
        i, j = np.vstack([edges, edges[:, ::-1]]).T
        weights = 1 / norm(points[i]-points[j])**2
        adjacency = coo_matrix((weights, (i,j)), shape=(len(points),)*2).tocsr()
        lap = diags(np.asarray(adjacency.sum(1)).ravel())-adjacency
        self.solve = splu(lap[self.inner][:, self.inner].tocsc())
        self.coupling = adjacency[self.inner][:, self.boundary]
        self.count = np.bincount(np.concatenate(self.members), minlength=len(points))
        self.span = np.max(abs(points[:, 1]))

    def displacement(self, height):
        start = np.zeros(len(self.panels))
        end = np.array([p.length for p in self.panels])
        for i in range(4):
            left, right = self.panels[i:i+2]
            def difference(s):
                return left.at(s[0], height)-right.at(s[1], height)
            hit = root(difference, [left.length, 0])
            if norm(difference(hit.x)) > 1e-8:
                raise ValueError('Offset curve junction failed')
            end[i], start[i+1] = hit.x
        delta = np.zeros((len(self.points), 2))
        for i, (panel, nodes, s) in enumerate(zip(self.panels, self.members, self.parameters)):
            # Redistribute junction motion locally while keeping arclength monotone.
            t = s/panel.length
            decay = min(5., panel.length*.5)
            w0 = (1-t)*np.exp(-s/decay)
            w1 = t*np.exp(-(panel.length-s)/decay)
            mapped = s + start[i]*w0 + (end[i]-panel.length)*w1
            delta[nodes] += panel.at(mapped, height)-panel.at(s, 0)
        delta[self.boundary] /= self.count[self.boundary, None]
        delta[self.inner] = self.solve.solve(self.coupling @ delta[self.boundary])
        y = self.points[:, 1]
        shift_y = height*np.sign(y)*np.exp(-(self.span-abs(y))/5.)
        return np.column_stack((delta[:, 0], shift_y, delta[:, 1]))


def jacobian(points, blocks):
    gmsh.clear()
    gmsh.model.add('shell')
    entity = gmsh.model.addDiscreteEntity(3)
    gmsh.model.mesh.addNodes(3, entity, np.arange(1, len(points)+1), points.ravel())
    result = {}
    offset = 1
    for shape, f, code in zip(('wedge','hex'), blocks, (6,5)):
        ids = np.arange(offset, offset+len(f))
        conn = np.column_stack((f, f+len(points)//2))
        gmsh.model.mesh.addElementsByType(entity, code, ids, (conn+1).ravel())
        values = gmsh.model.mesh.getElementQualities(ids, 'minDetJac')
        if not np.all(np.isfinite(values) & (values > 0)):
            raise ValueError(f'Invalid signed Jacobian for {shape}: {np.min(values)}')
        result[shape] = summary(values)
        offset += len(f)
    return result


def interface_quality(points, blocks, previous, following):
    angles, skews = [], []
    for f, before, after in zip(blocks, np.split(previous, [len(blocks[0])]), np.split(following, [len(blocks[0])])):
        cf, sf = face_geometry(points[f])
        d = after-before
        unit = sf/norm(sf)[:, None]
        projection = dot(d, unit)
        if np.any(projection <= 0):
            raise ValueError('Inverted cross-layer owner-neighbour angle')
        angles.extend(np.degrees(np.arccos(np.clip(projection/norm(d), -1, 1))))
        diff = cf-before
        skew = diff-d*(dot(diff, unit)/projection)[:, None]
        axis = skew/np.maximum(norm(skew), 1e-30)[:, None]
        scale = np.maximum(.2*norm(d), abs(dot(points[f]-cf[:, None],axis[:, None])).max(1))
        skews.extend(norm(skew)/scale)
    return dict(nonorthogonality_deg=summary(angles), skewness=summary(skews))


def check_intersections(points, triangles):
    # Optional MSVC build of face_intersections.cpp; the NumPy fallback uses
    # the same inset and separating axes.
    dll = HERE/'__pycache__'/'face_intersections.dll'
    if not dll.exists():
        return overlap_count(points, triangles)
    check = ctypes.CDLL(str(dll)).intersection_count
    check.argtypes = [np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS'),
                      np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS'), ctypes.c_int]
    check.restype = ctypes.c_longlong
    return check(np.ascontiguousarray(points), np.ascontiguousarray(triangles, dtype=np.int32), len(triangles))


def export_vtu(rings, blocks, patches, labels, path):
    from vtkmodules.vtkCommonCore import vtkPoints, vtkStringArray
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkUnstructuredGrid
    from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader, vtkXMLUnstructuredGridWriter
    from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy

    source = vtkXMLUnstructuredGridReader()
    source.SetFileName(str(HERE/'first_layer/hydrofoil_layer.vtu'))
    source.Update()
    original = source.GetOutput()
    n = len(rings[0])
    first = np.concatenate(rings[:2])
    assert np.array_equal(first, vtk_to_numpy(original.GetPoints().GetData()))
    expected = []
    for base in blocks:
        f = base[:, [0,2,1]] if base.shape[1]==3 else base
        expected.append(np.column_stack((f, f+n)).ravel())
    one = np.concatenate(expected).astype(np.int32)
    assert np.array_equal(one, vtk_to_numpy(original.GetCells().GetConnectivityArray()))
    patch = np.concatenate(patches).astype(np.int32)
    assert np.array_equal(patch, vtk_to_numpy(original.GetCellData().GetArray('source_patch_id')))
    layers = len(rings)-1
    offsets = vtk_to_numpy(original.GetCells().GetOffsetsArray()).astype(np.int32)
    offsets = np.r_[np.concatenate([offsets[:-1]+i*len(one) for i in range(layers)]), layers*len(one)].astype(np.int32)
    connectivity = np.concatenate([one+i*n for i in range(layers)])
    types = np.tile(vtk_to_numpy(original.GetCellTypes()), layers)
    points = np.concatenate(rings)
    coords = vtkPoints()
    coords.SetData(numpy_to_vtk(points))
    cells = vtkCellArray()
    cells.SetData(numpy_to_vtk(offsets), numpy_to_vtk(connectivity))
    grid = vtkUnstructuredGrid()
    grid.SetPoints(coords)
    grid.SetCells(numpy_to_vtk(types), cells)
    data = {'layer_index':np.repeat(np.arange(1,layers+1,dtype=np.int32), len(patch)),
            'source_patch_id':np.tile(patch,layers),
            'physical_id':np.full(len(types),labels['physical_ids']['fluid_layer'],dtype=np.int32)}
    for k,v in data.items():
        arr = numpy_to_vtk(v)
        arr.SetName(k)
        grid.GetCellData().AddArray(arr)
    for key in ('physical_name_by_id','boundary_type_by_id'):
        a = vtkStringArray()
        a.SetName(key)
        a.SetNumberOfValues(max(labels['physical_ids'].values())+1)
        for name, idx in labels['physical_ids'].items():
            a.SetValue(idx,name if key=='physical_name_by_id' else labels['boundary_types'].get(name,'volume'))
        grid.GetFieldData().AddArray(a)
    writer = vtkXMLUnstructuredGridWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(grid)
    writer.SetDataModeToAppended()
    writer.SetCompressorTypeToZLib()
    if not writer.Write(): raise IOError(path)
    reader = vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(path))
    reader.Update()
    g = reader.GetOutput()
    assert not reader.GetErrorCode() and g.GetNumberOfCells()==layers*len(patch)
    for x,y in ((g.GetPoints().GetData(),points), (g.GetCells().GetConnectivityArray(),connectivity),
                (g.GetCells().GetOffsetsArray(),offsets), (g.GetCellTypes(),types)):
        assert np.array_equal(vtk_to_numpy(x),y)
    for key,values in data.items():
        assert np.array_equal(vtk_to_numpy(g.GetCellData().GetArray(key)),values)
    for name, idx in labels['physical_ids'].items():
        assert g.GetFieldData().GetAbstractArray('physical_name_by_id').GetValue(idx)==name
    return {'points':len(points),'cells':len(types),'hexahedra':layers*len(blocks[1]),
            'wedges':layers*len(blocks[0]),'binary_vtu_round_trip':'passed'}


def verify_exterior_and_volumes(path, patch_ids, layers):
    from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader
    from vtkmodules.vtkFiltersGeometry import vtkDataSetSurfaceFilter
    from vtkmodules.vtkFiltersVerdict import vtkCellSizeFilter
    from vtkmodules.util.numpy_support import vtk_to_numpy

    reader = vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(path))
    reader.Update()
    sizes = vtkCellSizeFilter()
    sizes.SetInputConnection(reader.GetOutputPort())
    sizes.ComputeAreaOff()
    sizes.ComputeLengthOff()
    sizes.ComputeVertexCountOff()
    sizes.Update()
    volumes = vtk_to_numpy(sizes.GetOutput().GetCellData().GetArray('Volume'))
    if not np.all(np.isfinite(volumes) & (volumes>0)):
        raise ValueError('Invalid volume in independent VTU readback')
    skin = vtkDataSetSurfaceFilter()
    skin.SetInputConnection(reader.GetOutputPort())
    skin.Update()
    data = skin.GetOutput().GetCellData()
    layer = vtk_to_numpy(data.GetArray('layer_index'))
    patch = vtk_to_numpy(data.GetArray('source_patch_id'))
    expected = np.bincount(patch_ids)
    if set(layer)!={1,layers}:
        raise ValueError('Exposed internal layer')
    for i in set(layer):
        assert np.array_equal(np.bincount(patch[layer==i]),expected*(2 if layers==1 else 1))
    return dict(exposed_faces_per_skin=len(patch_ids),vtk_minimum_volume_mm3=float(volumes.min()),
                patch_face_counts_per_skin=expected.tolist(),exposed_internal_faces=0)


def read_grid(path):
    from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader
    reader = vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(path))
    reader.Update()
    if reader.GetErrorCode() or not reader.GetOutput().GetNumberOfCells():
        raise IOError(path)
    return reader.GetOutput()


def verify_saved_prefix(original, path):
    from vtkmodules.util.numpy_support import vtk_to_numpy
    extended = read_grid(path)
    for get in (lambda g:g.GetPoints().GetData(), lambda g:g.GetCells().GetConnectivityArray(),
                lambda g:g.GetCells().GetOffsetsArray(), lambda g:g.GetCellTypes()):
        a, b = (vtk_to_numpy(get(grid)) for grid in (original, extended))
        if a.dtype != b.dtype or a.tobytes() != b[:len(a)].tobytes():
            raise ValueError('Previously saved geometry or topology changed')
    for i in range(original.GetCellData().GetNumberOfArrays()):
        name = original.GetCellData().GetArrayName(i)
        a, b = (vtk_to_numpy(grid.GetCellData().GetArray(name)) for grid in (original,extended))
        if a.dtype != b.dtype or a.tobytes() != b[:len(a)].tobytes():
            raise ValueError(f'Previously saved cell array changed: {name}')
    for i in range(original.GetFieldData().GetNumberOfArrays()):
        a = original.GetFieldData().GetAbstractArray(i)
        b = extended.GetFieldData().GetAbstractArray(a.GetName())
        if b is None or a.GetNumberOfValues()!=b.GetNumberOfValues() or any(
                a.GetValue(j)!=b.GetValue(j) for j in range(a.GetNumberOfValues())):
            raise ValueError('Previously saved patch metadata changed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layers', type=int, default=20)
    parser.add_argument('--growth', type=float, default=1.2)
    parser.add_argument('--out', type=Path, default=HERE/'layer_stack_20')
    parser.add_argument('--extend', type=Path, help='VTU stack with an adjacent quality.json')
    args = parser.parse_args()
    if args.layers<1 or not np.isfinite(args.growth) or args.growth<1:
        parser.error('Expected positive layer count and growth >= 1')
    if args.extend and args.extend.resolve().parent == args.out.resolve():
        parser.error('Use a separate output directory for the extended stack')
    args.out.mkdir(parents=True, exist_ok=True)
    m = meshio.read(HERE/'first_layer/hydrofoil_layer.msh')
    s = meshio.read(HERE/'quad_surface/hydrofoil_surface.msh')
    labels = json.loads((HERE/'first_layer/quality.json').read_text())
    h1 = labels['thickness_setting_mm']
    blocks = [s.cells_dict[k] for k in ('triangle','quad')]
    geometry = [s.cell_data_dict['gmsh:geometrical'][k] for k in ('triangle','quad')]
    patches = [s.cell_data_dict['gmsh:physical'][k] for k in ('triangle','quad')]
    assert set(np.concatenate(patches))=={labels['physical_ids'][k] for k in s.field_data}
    assert len([k for k in s.field_data if k.startswith('air_inlet_')])==45
    n = len(s.points)
    assert np.array_equal(m.points[:n],s.points)
    for f, kind in zip(blocks, ('wedge','hexahedron')):
        assert np.array_equal(m.cells_dict[kind],np.column_stack((f,f+n)))
    fronts = ParallelFronts(s.points,blocks,geometry,HERE.parent/'naca_0015_45_inlets.zip')
    rings = [m.points[:n],m.points[n:]]
    reference = rings[1]-fronts.displacement(h1)
    previous = rib = None
    rows = []
    H = 0.
    if args.extend:
        from vtkmodules.util.numpy_support import vtk_to_numpy
        saved = read_grid(args.extend)
        report = json.loads(args.extend.with_name('quality.json').read_text())
        rows = report['layers']
        count = len(rows)
        if not 1 <= count < args.layers or (h1,args.growth)!=(report['first_layer_mm'],report['growth']):
            raise ValueError('Incompatible existing layer count or spacing')
        points = vtk_to_numpy(saved.GetPoints().GetData())
        rings = list(points.reshape(count+1,n,3))
        if not np.array_equal(points[:2*n],m.points):
            raise ValueError('First layer differs from source geometry')
        H = rows[-1]['cumulative_mm']
        if not np.allclose(rings[-1],reference+fronts.displacement(H),atol=1e-10,rtol=0):
            raise ValueError('Existing outer front does not match extrusion geometry')
        _,_,rib = layer_faces(points[:2*n],blocks,fronts.junctions)
        _,_,_,previous = layer_faces(points[-2*n:],blocks,fronts.junctions,
                                     rib_columns=rib,return_centres=True)
    gmsh.initialize()
    gmsh.option.setNumber('General.Terminal',0)
    try:
        for i in range(len(rows),args.layers):
            step = h1*args.growth**i
            H += step
            if i:
                rings.append(reference+fronts.displacement(H))
            xyz = np.vstack(rings[-2:])
            if not np.all(np.isfinite(xyz)): raise ValueError('Nonfinite coordinates')
            jacs = jacobian(xyz,blocks)
            metrics, triangles, rib, centres = layer_faces(xyz,blocks,fronts.junctions,
                                                          rib_columns=rib,return_centres=True)
            metrics['source_columns_within_1mm_of_rib_junction'] = metrics.pop('within_1mm_of_rib_junction')
            if previous is not None:
                metrics['interface_to_previous'] = interface_quality(rings[-2],blocks,previous,centres)
            previous = centres
            intersections = check_intersections(xyz,triangles)
            if intersections: raise ValueError(f'Layer {i+1}: {intersections} intersecting triangle pairs')
            metrics.update(layer=i+1,nominal_thickness_mm=step,cumulative_mm=H,
                           minimum_jacobian_mm3_by_type=jacs,intersecting_face_triangle_pairs=intersections)
            rows.append(metrics)
            print(f'Layer {i+1:2} / {args.layers}: {H:.6f} mm, minimum volume {metrics["volume_mm3"]["min"]:.6g}, intersections {intersections}',flush=True)
    except ValueError as exc:
        (args.out/'stopped.json').write_text(json.dumps(dict(failed_layer=i+1,reason=str(exc),
                                             last_valid_layer=len(rows),accepted_layers=rows),indent=2))
        raise
    finally:
        gmsh.finalize()
    with TemporaryDirectory(dir=args.out) as tmp:
        path = Path(tmp)/'hydrofoil_layers.vtu'
        result = export_vtu(rings,blocks,patches,labels,path)
        result['readback_checks'] = verify_exterior_and_volumes(path,np.concatenate(patches),args.layers)
        if args.extend:
            verify_saved_prefix(saved,path)
            result['verified_original_layers'] = count
        result.update(first_layer_mm=h1,growth=args.growth,total_nominal_height_mm=H,
                      air_inlets=45,physical_ids=labels['physical_ids'],layers=rows)
        quality = Path(tmp)/'quality.json'
        quality.write_text(json.dumps(result,indent=2)+'\n')
        path.replace(args.out/path.name)
        quality.replace(args.out/quality.name)


if __name__=='__main__':
    main()
