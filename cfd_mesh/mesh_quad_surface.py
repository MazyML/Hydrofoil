"""Mesh the labeled NACA0015 surface from the geometry ZIP; all lengths are mm."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile

import gmsh
import meshio
import numpy as np
from scipy.spatial import cKDTree
from vtkmodules.vtkCommonCore import vtkPoints, vtkStringArray
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkIOLegacy import vtkPolyDataWriter, vtkPolyDataReader
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Sizes:
    smooth: float = 1.6
    rib: float = 0.28
    inlet: float = 0.10
    leading: float = 0.26
    trailing: float = 0.15
    slope: float = 0.25  # Maximum change in target edge length per mm of distance.


def load_geometry(archive):
    with zipfile.ZipFile(archive) as z, TemporaryDirectory() as tmp:
        prefix = 'naca_0015_45_inlets/'
        spec = json.loads(z.read(prefix + 'geometry.json'))
        path = Path(tmp) / 'input.msh'
        path.write_bytes(z.read(prefix + 'named_regions.msh'))
        source = meshio.read(path)
    return source, spec


def end_outline(source):
    # Walk the actual perimeter of the negative-y cap in the attachment.
    p = source.points
    t = source.cells_dict['triangle']
    cap = t[np.all(p[t, 1] == p[:, 1].min(), axis=1)]
    edges = np.concatenate([cap[:, [0, 1]], cap[:, [1, 2]], cap[:, [2, 0]]])
    unique, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    adjacency = {}
    for a, b in unique[counts == 1]:
        adjacency.setdefault(a, []).append(b)
        adjacency.setdefault(b, []).append(a)
    start = min(adjacency, key=lambda i: p[i, 0])
    order = [start, max(adjacency[start], key=lambda i: p[i, 2])]
    while len(order) < len(adjacency):
        a, b = adjacency[order[-1]]
        order.append(b if a == order[-2] else a)
    if len(set(order)) != len(order) or start not in adjacency[order[-1]]:
        raise ValueError('Invalid cap perimeter')
    return p[order]


def geometry(source, spec):
    occ = gmsh.model.occ
    outline = end_outline(source)
    directions = np.roll(outline, -1, axis=0) - outline
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    corners = np.flatnonzero((directions * np.roll(directions, 1, axis=0)).sum(1)
                             < np.cos(np.radians(45)))
    a, b, upper, lower = corners
    center = (outline[a] + outline[b]) / 2
    cache = {}

    def point(p):
        key = tuple(p)
        if key not in cache:
            cache[key] = occ.addPoint(*p)
        return cache[key]

    def spline(points):
        return occ.addSpline([point(p) for p in points])

    # Reconstruct the circular rib from its diameter and the original foil curves
    # from the archived cross section. Split the semicircle at its apex.
    radius = spec['rib_radius_mm']
    diameter = outline[b] - outline[a]
    normal = np.array([-diameter[2], 0, diameter[0]]) / np.linalg.norm(diameter)
    apex = center + np.linalg.norm(diameter) * 0.5 * normal
    curves = [spline(outline[:a+1]),
              occ.addCircleArc(point(outline[a]), point(center), point(apex)),
              occ.addCircleArc(point(apex), point(center), point(outline[b])),
              spline(outline[b:upper+1]), occ.addLine(point(outline[upper]), point(outline[lower])),
              spline(np.vstack([outline[lower:], outline[0]]))]
    cap = occ.addPlaneSurface([occ.addCurveLoop(curves)])
    span = np.ptp(source.points[:, 1])
    body, = [t for d, t in occ.extrude([(2, cap)], 0, span, 0) if d == 3]
    occ.synchronize()
    downstream, = [(d,t) for d,t in gmsh.model.getBoundary([(3,body)], oriented=False)
                   if gmsh.model.getType(d,t) == 'Cylinder' and occ.getCenterOfMass(d,t)[0] > center[0]]
    ports = spec['inlets']
    axis = np.asarray(spec.get('projection_axis', [1., 0., 0.]))
    cutters = []
    for port in ports:
        origin = np.array([port['center_x_mm'], port['center_y_mm'], port['center_z_mm']]) - radius*axis
        cutters.append((3, occ.addCylinder(*origin, *(2*radius*axis), port['diameter_mm']/2)))
    discs, _ = occ.intersect([downstream], cutters, removeObject=False)
    pieces, mapping = occ.fragment([(3,body)], discs)
    occ.synchronize()
    body, = [t for d,t in pieces if d == 3]
    gmsh.model.mesh.setOutwardOrientation(body)
    surfaces = {t for d,t in gmsh.model.getBoundary([(3,body)], oriented=False)}
    patches = {}
    inlet_tags = {t for mapped in mapping[1:] for d,t in mapped if d == 2}
    patches['hydrofoil_wall'] = sorted(surfaces - inlet_tags)
    for port, tag in zip(ports, sorted(inlet_tags, key=lambda t: occ.getCenterOfMass(2,t)[1])):
        if abs(occ.getCenterOfMass(2,tag)[1]-port['center_y_mm']) > 0.001:
            raise ValueError('Inlet position mismatch')
        patches[port['name']] = [tag]
    if set(patches) != set(source.field_data) or not inlet_tags <= surfaces:
        raise ValueError('Source patch mapping mismatch')
    for name,tags in patches.items():
        gmsh.model.addPhysicalGroup(2,tags,int(source.field_data[name][0]),name=name)
    return center, outline[0], outline[upper], patches


def mesh_surface(source, spec, sizes):
    center, nose, tail, patches = geometry(source, spec)
    ports = spec['inlets']
    centers = np.array([[p['center_x_mm'],p['center_y_mm'],p['center_z_mm']] for p in ports])
    span_spacing = spec['center_spacing_mm']

    def target(dim, tag, x, y, z, suggested):
        i = min(len(ports)-1,max(0,round((y-centers[0,1])/span_spacing)))
        px,py,pz = centers[i]
        port_distance = max(0, ((x-px)**2+(y-py)**2+(z-pz)**2)**0.5 - ports[i]['diameter_mm']*0.65)
        rib_distance = max(0, np.hypot(x-center[0],z-center[2])-spec['rib_radius_mm'])
        return min(sizes.smooth, sizes.inlet+sizes.slope*port_distance,
                   sizes.rib+sizes.slope*rib_distance,
                   sizes.leading+sizes.slope*np.hypot(x-nose[0],z-nose[2]),
                   sizes.trailing+sizes.slope*np.hypot(x-tail[0],z))

    gmsh.model.mesh.setSizeCallback(target)
    gmsh.option.setNumber('Mesh.MeshSizeExtendFromBoundary',0)
    gmsh.option.setNumber('Mesh.MeshSizeFromPoints',0)
    gmsh.option.setNumber('Mesh.Algorithm',8)
    gmsh.option.setNumber('Mesh.RecombinationAlgorithm',1)
    gmsh.option.setNumber('Mesh.RecombineMinimumQuality',0.30)
    for tags in patches.values():
        for tag in tags:
            gmsh.model.mesh.setRecombine(2,tag)
    gmsh.model.mesh.generate(2)
    gmsh.model.mesh.optimize('Relocate2D', niter=5)


def write_vtk(path, points, blocks, ids, names):
    mesh = vtkPolyData()
    coords = vtkPoints()
    coords.SetData(numpy_to_vtk(points, deep=True))
    mesh.SetPoints(coords)
    cells = vtkCellArray()
    sizes = np.concatenate([np.full(len(b), b.shape[1]) for b in blocks])
    offsets = np.r_[0,sizes.cumsum()].astype(np.int64)
    connectivity = np.concatenate([b.ravel() for b in blocks]).astype(np.int64)
    cells.SetData(numpy_to_vtkIdTypeArray(offsets,deep=True),
                  numpy_to_vtkIdTypeArray(connectivity,deep=True))
    mesh.SetPolys(cells)
    labels = numpy_to_vtk(ids,deep=True)
    labels.SetName('patch_id')
    mesh.GetCellData().SetScalars(labels)
    lookup = vtkStringArray()
    lookup.SetName('patch_name_by_id')
    lookup.SetNumberOfValues(max(names)+1)
    for i,name in names.items():
        lookup.SetValue(i,name)
    mesh.GetFieldData().AddArray(lookup)
    writer = vtkPolyDataWriter()
    writer.SetFileName(str(path)); writer.SetFileTypeToBinary(); writer.SetInputData(mesh)
    if not writer.Write():
        raise IOError(path)
    reader = vtkPolyDataReader()
    reader.SetFileName(str(path)); reader.Update()
    output = reader.GetOutput()
    if output.GetNumberOfPolys() != len(ids) or not np.array_equal(
            np.asarray(output.GetCellData().GetScalars()), ids):
        raise IOError('VTK round trip failed')


def overlap_count(points, triangles):
    # Separating-axis test for intersecting triangle interiors, including
    # coplanar pairs. A tiny inset excludes intended shared edges and vertices.
    xyz = points[triangles]
    centers = xyz.mean(axis=1)
    xyz = centers[:,None,:] + (xyz-centers[:,None,:])*(1-1e-7)
    radii = np.linalg.norm(xyz-centers[:,None,:],axis=2).max(axis=1)
    lower,upper = xyz.min(axis=1),xyz.max(axis=1)
    tree = cKDTree(centers)
    total = 0
    for start in range(0,len(triangles),512):
        rows = np.arange(start,min(start+512,len(triangles)))
        pairs = tree.query_ball_point(centers[rows],radii[rows]+radii.max())
        i = np.repeat(rows,[len(row) for row in pairs])
        j = np.concatenate(pairs).astype(int)
        keep = (i<j) & (np.linalg.norm(centers[i]-centers[j],axis=1)<=radii[i]+radii[j])
        keep &= np.all(lower[i]<=upper[j],axis=1) & np.all(lower[j]<=upper[i],axis=1)
        a,b = xyz[i[keep]],xyz[j[keep]]
        if not len(a): continue
        ea = np.roll(a,-1,axis=1)-a
        eb = np.roll(b,-1,axis=1)-b
        na,nb = np.cross(ea[:,0],ea[:,1]),np.cross(eb[:,0],eb[:,1])
        axes = [na,nb]
        for k in range(3):
            axes.extend([np.cross(na,ea[:,k]),np.cross(nb,eb[:,k])])
            axes.extend(np.cross(ea[:,k],eb[:,l]) for l in range(3))
        intersect = np.ones(len(a),dtype=bool)
        for axis in axes:
            pa=np.einsum('nij,nj->ni',a,axis)
            pb=np.einsum('nij,nj->ni',b,axis)
            intersect &= (pa.max(1)>=pb.min(1)) & (pb.max(1)>=pa.min(1))
        total += int(intersect.sum())
    return total


def run(archive, out, sizes):
    source,spec = load_geometry(archive)
    out.mkdir(parents=True,exist_ok=True)
    msh = out/'hydrofoil_surface.msh'
    gmsh.initialize()
    try:
        gmsh.model.add('ribbed_NACA0015')
        mesh_surface(source,spec,sizes)
        quality = {}
        for typ in gmsh.model.mesh.getElementTypes(2):
            tags,_ = gmsh.model.mesh.getElementsByType(typ)
            q = gmsh.model.mesh.getElementQualities(tags,'minSICN')
            quality[gmsh.model.mesh.getElementProperties(typ)[0]] = dict(
                count=len(q), minimum=float(q.min()), p01=float(np.percentile(q,1)),
                median=float(np.median(q)), below_0_2=int((q<0.2).sum()))
        gmsh.option.setNumber('Mesh.Binary',1)
        gmsh.write(str(msh))
    finally:
        gmsh.finalize()
    mesh = meshio.read(msh)
    blocks = [b.data for b in mesh.cells]
    if any(b.type not in ('triangle','quad') for b in mesh.cells):
        raise ValueError('Expected only surface elements')
    ids = np.concatenate(mesh.cell_data['gmsh:physical'])
    names = {int(v[0]):k for k,v in mesh.field_data.items()}
    if set(names.values())!=set(source.field_data) or set(ids)!=set(names):
        raise ValueError('Missing physical patch')
    points = mesh.points
    edges=np.concatenate([np.stack([b,np.roll(b,-1,axis=1)],axis=-1).reshape(-1,2) for b in blocks])
    labels=np.concatenate([np.repeat(group,b.shape[1]) for b,group in zip(blocks,mesh.cell_data['gmsh:physical'])])
    undirected=np.sort(edges,axis=1)
    order=np.lexsort((undirected[:,1],undirected[:,0]))
    pairs,counts=np.unique(undirected[order],axis=0,return_counts=True)
    if np.any(counts!=2) or not np.array_equal(edges[order[::2]],edges[order[1::2],::-1]):
        raise ValueError('Open, nonmanifold or inconsistently oriented mesh')
    region_pairs=labels[order].reshape(-1,2)
    rims=region_pairs[region_pairs[:,0]!=region_pairs[:,1]]
    wall=int(mesh.field_data['hydrofoil_wall'][0])
    if not np.all((rims==wall).any(axis=1)) or set(rims.ravel())!=set(names):
        raise ValueError('Invalid inlet-wall interfaces')
    seam_edges=pairs[region_pairs[:,0]!=region_pairs[:,1]]
    projected_area_errors=[]
    max_radial_error=0.
    nx,_,nz=spec.get('projection_axis',[1.,0.,0.])
    basis=np.array([[0.,1.,0.],[-nz,0.,nx]]).T
    for port in spec['inlets']:
        group=int(source.field_data[port['name']][0])
        rim=seam_edges[(rims==group).any(axis=1)]
        nodes,degree=np.unique(rim,return_counts=True)
        if not np.all(degree==2):
            raise ValueError('Broken inlet rim: '+port['name'])
        center=np.array([port['center_x_mm'],port['center_y_mm'],port['center_z_mm']])
        radius=np.linalg.norm((points[nodes]-center)@basis,axis=1)
        max_radial_error=max(max_radial_error,float(abs(radius-port['diameter_mm']/2).max()))
        projected=0.
        for faces,groups in zip(blocks,mesh.cell_data['gmsh:physical']):
            yz=(points[faces[groups==group]]-center)@basis
            following=np.roll(yz,-1,axis=1)
            projected+=((yz[:,:,0]*following[:,:,1]-yz[:,:,1]*following[:,:,0]).sum()/2)
        projected_area_errors.append(abs(abs(projected)/port['projected_area_mm2']-1))
    lengths=np.linalg.norm(points[pairs[:,1]]-points[pairs[:,0]],axis=1)
    triangles=np.concatenate([part for b in blocks for part in
                              ([b] if b.shape[1]==3 else [b[:,[0,1,2]],b[:,[0,2,3]]])])
    overlaps=overlap_count(points,triangles)
    if overlaps or min(q['minimum'] for q in quality.values())<=0:
        raise ValueError(f'Intersecting triangle pairs: {overlaps}; quality: {quality}')
    write_vtk(out/'hydrofoil_surface.vtk',points,blocks,ids,names)
    volume=(np.einsum('ij,ij->i',points[triangles[:,0]],np.cross(
            points[triangles[:,1]],points[triangles[:,2]]))).sum()/6
    report=dict(units='mm',sizes=vars(sizes),min_edge_mm=float(lengths.min()),
                max_edge_mm=float(lengths.max()),physical_patches=names,minSICN=quality,
                element_percent={k:100*v['count']/len(ids) for k,v in quality.items()},
                maximum_inlet_rim_radial_error_mm=max_radial_error,
                maximum_projected_inlet_area_difference_percent=100*max(projected_area_errors),
                enclosed_volume_mm3=float(volume),
                archive_enclosed_volume_mm3=spec['verification']['enclosed_volume_mm3'],
                intersecting_triangle_pairs=overlaps,open_or_nonmanifold_edges=0,
                inlet_wall_edges=len(rims))
    (out/'quality.json').write_text(json.dumps(report,indent=2)+'\n')
    print(quality,report['min_edge_mm'],report['max_edge_mm'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,default=ROOT/'naca_0015_45_inlets.zip')
    parser.add_argument('--out',type=Path,default=ROOT/'cfd_mesh'/'quad_surface')
    for key,value in vars(Sizes()).items():
        parser.add_argument('--'+key,type=float,default=value)
    args=parser.parse_args()
    sizes=Sizes(**{key:getattr(args,key) for key in vars(Sizes())})
    if any(v<=0 or not np.isfinite(v) for v in vars(sizes).values()):
        parser.error('Sizes and transition slope must be finite and positive')
    run(args.archive,args.out,sizes)

