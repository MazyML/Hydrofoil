"""Extrude a closed, outward-oriented Gmsh surface by one layer (millimetres)."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import gmsh
import meshio
import numpy as np
from vtkmodules.vtkCommonCore import vtkStringArray
from vtkmodules.vtkIOLegacy import vtkUnstructuredGridReader, vtkUnstructuredGridWriter

from mesh_quad_surface import overlap_count

HERE = Path(__file__).resolve().parent
TYPES = {3: ('triangle', 'wedge'), 4: ('quad', 'hexahedron')}


def dot(a, b):
    return np.einsum('...i,...i->...', a, b)


def norm(a):
    return np.linalg.norm(a, axis=-1)


def summary(a):
    return dict(min=float(np.min(a)), median=float(np.median(a)),
                p99=float(np.percentile(a, 99)), max=float(np.max(a)))


def face_geometry(x):
    middle = x.mean(axis=1)
    corners = x-middle[:, None]
    cross = np.cross(corners, np.roll(corners, -1, axis=1))
    weights = norm(cross)
    fc = middle + ((corners+np.roll(corners,-1,axis=1))*weights[:,:,None]).sum(1)/(3*weights.sum(1)[:,None])
    return fc, cross.sum(1)/2


def extrusion(points, blocks, surfaces, thickness):
    # Average normals within each CAD surface. At a crease, intersect the
    # offset tangent planes so both adjacent faces receive the requested offset.
    matrix = np.zeros((len(points),3,3))
    rhs = np.zeros_like(points)
    for surface in np.unique(np.concatenate(surfaces)):
        normals = np.zeros_like(points)
        for faces, tags in zip(blocks, surfaces):
            f = faces[tags==surface]
            x = points[f]
            prev = np.roll(x,1,axis=1)-x
            nxt = np.roll(x,-1,axis=1)-x
            corner = np.cross(nxt,prev)
            magnitude = norm(corner)
            angles = np.arctan2(magnitude,dot(prev,nxt))
            np.add.at(normals,f,corner*(angles/magnitude)[:,:,None])
        used = norm(normals)>0
        n = normals[used]/norm(normals[used])[:,None]
        matrix[used] += n[:,:,None]*n[:,None,:]
        rhs[used] += n
    return thickness*np.einsum('nij,nj->ni',np.linalg.pinv(matrix,rcond=1e-4,hermitian=True),rhs)


def layer_faces(points, blocks, junctions, *, rib_columns=None, return_centres=False):
    """Compute finite-volume centres and the unique faces of this one-cell shell."""
    n = len(points)//2
    edges, owners = [], []
    records = []
    start = 0
    heights = []
    for f in blocks:
        own = np.arange(start,start+len(f))
        start += len(f)
        # Keep the same diagonal on both skins of each warped quadrilateral.
        for side in (np.roll(f[:,::-1],1,axis=1), f+n):
            records.append((side,own,np.full(len(f),-1)))
        cf,sf = face_geometry(points[f])
        ct,_ = face_geometry(points[f+n])
        heights.append(dot(ct-cf,sf)/norm(sf))
        edges.append(np.stack((f,np.roll(f,-1,axis=1)),axis=2).reshape(-1,2))
        owners.append(np.repeat(own,f.shape[1]))
    e = np.vstack(edges)
    owner = np.concatenate(owners)
    keys = np.sort(e,axis=1)
    _,first,inverse,count = np.unique(keys,axis=0,return_counts=True,return_index=True,return_inverse=True)
    if np.any(count!=2):
        raise ValueError('Source edges are open or nonmanifold')
    last = np.empty(len(first),int)
    last[inverse] = np.arange(len(e))
    if not np.array_equal(e[first],e[last,::-1]):
        raise ValueError('Inconsistent surface orientation')
    a,b = e[first].T
    records.append((np.column_stack((a,b,b+n,a+n)),owner[first],owner[last]))
    approximate = np.vstack([(points[f]+points[f+n]).mean(1)/2 for f in blocks])
    volumes = np.zeros(start)
    moment = np.zeros_like(approximate)
    for f,own,nei in records:
        cf,sf = face_geometry(points[f])
        for cells,mask,sign in [(own,own>=0,1),(nei,nei>=0,-1)]:
            c = cells[mask]
            dr = cf[mask]-approximate[c]
            pyramid = sign*dot(sf[mask],dr)/3
            np.add.at(volumes,c,pyramid)
            np.add.at(moment,c,0.75*pyramid[:,None]*dr)
    if np.any(volumes<=0): raise ValueError('Nonpositive cell volume')
    centres = approximate + moment/volumes[:,None]
    # Both junction lines lie at the ends of the diameter of the 2 mm rib.
    rib = (np.linalg.norm(centres[:,None,[0,2]]-junctions,axis=2).min(1)<1.
           if rib_columns is None else rib_columns)
    angles, skews, rib_angles, rib_skews, triangles = [], [], [], [], []
    for f,own,nei in records:
        cf,sf = face_geometry(points[f])
        unit = sf/norm(sf)[:,None]
        cpf = cf-centres[own]
        internal = nei>=0
        d = unit*dot(cpf,unit)[:,None]
        d[internal] = centres[nei[internal]]-centres[own[internal]]
        if np.any(dot(d,unit)<=0): raise ValueError('Inverted owner-neighbour geometry')
        angle = np.degrees(np.arccos(np.clip(dot(d,unit)/norm(d),-1,1)))
        sv = cpf-d*(dot(cpf,unit)/dot(d,unit))[:,None]
        svhat = sv/np.maximum(norm(sv),1e-30)[:,None]
        fd = np.maximum(np.where(internal,0.2,0.4)*norm(d),
                        abs(dot(points[f]-cf[:,None],svhat[:,None])).max(1))
        skew = norm(sv)/fd
        near = rib[own] | (internal & rib[np.maximum(nei,0)])
        angles.extend(angle[internal]); skews.extend(skew)
        rib_angles.extend(angle[internal & near]); rib_skews.extend(skew[near])
        triangles.append(f[:,:3])
        if f.shape[1]==4: triangles.append(f[:,[0,2,3]])
    metrics = dict(volume_mm3=summary(volumes), face_normal_thickness_mm=summary(np.concatenate(heights)),
                   internal_nonorthogonality_deg=summary(angles), all_face_skewness=summary(skews),
                   within_1mm_of_rib_junction=dict(cells=int(rib.sum()),volume_mm3=summary(volumes[rib]),
                   internal_nonorthogonality_deg=summary(rib_angles),all_face_skewness=summary(rib_skews)))
    result = metrics,np.vstack(triangles),rib
    return (*result, centres) if return_centres else result


def generate(source, output, thickness):
    m = meshio.read(source)
    names = {k:int(v[0]) for k,v in m.field_data.items()}
    ports = {f'air_inlet_{i:03d}' for i in range(1,46)}
    if set(names)!=ports|{'hydrofoil_wall'}: raise ValueError('Unexpected source patches')
    blocks, physical, surfaces = [], [], []
    for size,(surface,_) in TYPES.items():
        blocks.append(m.cells_dict[surface])
        physical.append(m.cell_data_dict['gmsh:physical'][surface])
        surfaces.append(m.cell_data_dict['gmsh:geometrical'][surface])
    if set(np.concatenate(physical))!=set(names.values()): raise ValueError('Empty source patch')
    points = np.vstack([m.points,m.points+extrusion(m.points,blocks,surfaces,thickness)])
    n = len(m.points)
    # The rib shoulders are spanwise CAD edges shared by a cylinder and
    # a foil panel. Find their two endpoints on the negative-y end cap.
    endcap = np.isclose(m.points[:,1], m.points[:,1].min(), atol=1e-6, rtol=0)
    incident = np.zeros(n,int)
    for tag in np.unique(np.concatenate(surfaces)):
        seen = np.unique(np.concatenate([f[s==tag].ravel() for f,s in zip(blocks,surfaces)]))
        incident[seen] += 1
    corners = m.points[endcap & (incident>=3)]
    shoulders = corners[(corners[:,0]>40)&(corners[:,0]<50)]
    junctions = shoulders[np.argsort(shoulders[:,0])[[0,-1]]][:,[0,2]]
    metrics, triangles, rib = layer_faces(points,blocks,junctions)
    top = max(names.values())+1
    fluid = top+1
    groups = {**m.field_data,'layer_top':[top,2],'fluid_layer':[fluid,3]}
    patch_types = {k:('wall' if k=='hydrofoil_wall' else 'patch') for k in names}
    patch_types['layer_top']='patch'
    cells, ids = [], []
    for f,group in zip(blocks,physical):
        surface,volume = TYPES[f.shape[1]]
        cells.extend([(surface,np.roll(f[:,::-1],1,axis=1)),(surface,f+n),(volume,np.hstack((f,f+n)))])
        ids.extend([group,np.full(len(f),top),np.full(len(f),fluid)])
    output.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=output) as tmp:
        tmp = Path(tmp)
        msh = tmp/'hydrofoil_layer.msh'
        vtk = tmp/'hydrofoil_layer.vtk'
        meshio.write(msh,meshio.Mesh(points,cells,cell_data={'gmsh:physical':ids,'gmsh:geometrical':ids},
                                     field_data=groups),file_format='gmsh22',binary=True)
        gmsh.initialize()
        try:
            gmsh.option.setNumber('General.Terminal',0)
            gmsh.open(str(msh))
            determinants={}
            for typ in (6,5):
                tags,_=gmsh.model.mesh.getElementsByType(typ)
                jac=gmsh.model.mesh.getElementQualities(tags,'minDetJac')
                if np.any(jac<=0): raise ValueError('Inverted cell in Gmsh Jacobian check')
                determinants[gmsh.model.mesh.getElementProperties(typ)[0]]=summary(jac)
            metrics['minimum_jacobian_mm3_by_type']=determinants
        finally:
            gmsh.finalize()
        print('Checking all unique layer faces for intersections',flush=True)
        intersections=overlap_count(points,triangles)
        if intersections: raise ValueError(f'{intersections} intersecting face triangle pairs')
        metrics.update(intersecting_face_triangle_pairs=intersections,
                       thickness_setting_mm=thickness,hexahedra=len(blocks[1]),prisms=len(blocks[0]),
                       boundary_types=patch_types,physical_ids={k:int(v[0]) for k,v in groups.items()})
        meshio.write(vtk,meshio.Mesh(points,cells,cell_data={'physical_id':ids}),binary=True)
        reader=vtkUnstructuredGridReader()
        reader.SetFileName(str(vtk)); reader.Update()
        grid=reader.GetOutput()
        lookup=vtkStringArray()
        lookup.SetName('physical_name_by_id');lookup.SetNumberOfValues(fluid+1)
        kinds=vtkStringArray()
        kinds.SetName('boundary_type_by_id');kinds.SetNumberOfValues(fluid+1)
        for name,(i,_) in groups.items():
            lookup.SetValue(int(i),name);kinds.SetValue(int(i),patch_types.get(name,'volume'))
        grid.GetFieldData().AddArray(lookup);grid.GetFieldData().AddArray(kinds)
        writer=vtkUnstructuredGridWriter()
        writer.SetFileName(str(vtk));writer.SetInputData(grid);writer.SetFileTypeToBinary()
        if not writer.Write(): raise IOError(vtk)
        check=meshio.read(msh)
        for typ,base,labels in zip(('triangle','quad'),blocks,physical):
            assert np.array_equal(check.cells_dict[typ][:len(base)],np.roll(base[:,::-1],1,axis=1))
            assert np.array_equal(check.cell_data_dict['gmsh:physical'][typ][:len(base)],labels)
        (tmp/'quality.json').write_text(json.dumps(metrics,indent=2)+'\n')
        for path in (msh,vtk,tmp/'quality.json'): path.replace(output/path.name)
    print(json.dumps({k:v for k,v in metrics.items() if k not in ('physical_ids','boundary_types')},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--surface',type=Path,default=HERE/'quad_surface'/'hydrofoil_surface.msh')
    p.add_argument('--out',type=Path,default=HERE/'first_layer')
    p.add_argument('--thickness',type=float,default=0.008,help='Normal offset in mm')
    args=p.parse_args()
    if not np.isfinite(args.thickness) or args.thickness<=0: p.error('Thickness must be finite and positive')
    generate(args.surface,args.out,args.thickness)

