"""Inspect and repackage the saved 25-layer stack. All output coordinates come from the VTU."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy as values
from vtkmodules.vtkFiltersCore import vtkExtractCells, vtkConnectivityFilter, vtkStaticCleanUnstructuredGrid
from vtkmodules.vtkFiltersGeometry import vtkDataSetSurfaceFilter
from vtkmodules.vtkFiltersVerdict import vtkCellSizeFilter, vtkMeshQuality
from vtkmodules.vtkIOXML import (vtkXMLUnstructuredGridReader, vtkXMLPolyDataReader,
    vtkXMLPUnstructuredGridReader, vtkXMLUnstructuredGridWriter, vtkXMLPolyDataWriter)

ROOT = Path(__file__).resolve().parent/'layer_stack_25'
SOURCE = ROOT/'hydrofoil_layers.vtu'
OUT = ROOT/'paraview'
PIECES = 8


def read(kind, path):
    reader = kind()
    reader.SetFileName(str(path))
    errors = []
    reader.AddObserver('ErrorEvent', lambda *_: errors.append(True))
    reader.Update()
    if reader.GetErrorCode() or errors or not reader.GetOutput().GetNumberOfCells():
        raise IOError(path)
    return reader.GetOutput()


def array(data, name):
    a = numpy_to_vtk(np.ascontiguousarray(data), deep=True)
    a.SetName(name)
    return a


def write(kind, data, path):
    w = kind()
    w.SetFileName(str(path))
    w.SetInputData(data)
    w.SetDataModeToAppended()
    w.EncodeAppendedDataOff()
    w.SetCompressorTypeToZLib()
    if not w.Write() or w.GetErrorCode():
        raise IOError(path)


def topology(g):
    xyz = values(g.GetPoints().GetData())
    types = values(g.GetCellTypes())
    con = values(g.GetCells().GetConnectivityArray())
    off = values(g.GetCells().GetOffsetsArray())
    layer = values(g.GetCellData().GetArray('layer_index'))
    L = int(layer.max())
    nc, n = len(types)//L, len(xyz)//(L+1)
    assert L==25 and len(types)==nc*L and len(xyz)==n*(L+1) and np.isfinite(xyz).all()
    assert set(types)=={12,13} and off[0]==0 and off[-1]==len(con)
    assert np.array_equal(np.diff(off), np.where(types==12,8,6))
    assert con.min()==0 and con.max()==len(xyz)-1
    assert np.all(layer.reshape(L,nc)==np.arange(1,L+1)[:,None])
    # Each layer must use exactly the same ordered connectivity shifted by one ring.
    # Thus every horizontal internal face has exactly the same IDs on both sides.
    ring_conn = con[:off[nc]]
    for j in range(L):
        assert np.array_equal(types[j*nc:(j+1)*nc], types[:nc])
        assert np.array_equal(con[off[j*nc]:off[(j+1)*nc]],ring_conn+j*n)
    edges, owners = [], []
    ycenter = np.empty(nc)
    for code, width in ((13,3),(12,4)):
        cells = np.flatnonzero(types[:nc]==code)
        ids = con[off[cells,None]+np.arange(width*2)]
        bottom, top = np.hsplit(ids,2)
        assert np.array_equal(top,bottom+n) and np.all((bottom>=0)&(bottom<n))
        canonical = np.sort(bottom,axis=1)
        assert np.all(np.diff(canonical,axis=1)>0) and len(np.unique(canonical,axis=0))==len(cells)
        # The VTK wedge and hex use opposite winding for the first reference face.
        f = bottom[:,[0,2,1]] if code==13 else bottom
        edges.append(np.stack((f,np.roll(f,-1,axis=1)),axis=2).reshape(-1,2))
        owners.append(np.repeat(cells,width))
        ycenter[cells] = xyz[f,1].mean(1)
    edges = np.vstack(edges)
    owners = np.concatenate(owners)
    assert np.array_equal(np.unique(edges),np.arange(n))
    key = np.sort(edges,axis=1)
    order = np.lexsort((key[:,1],key[:,0]))
    a,b = order[::2],order[1::2]
    assert np.array_equal(edges[a],edges[b,::-1])
    assert np.all(np.any(key[a[1:]]!=key[a[:-1]],axis=1)) and np.all(owners[a]!=owners[b])
    graph = coo_matrix((np.ones(len(a),dtype=np.uint8),(owners[a],owners[b])),shape=(nc,nc))
    regions = connected_components(graph,directed=False,return_labels=False)
    assert regions==1
    result = dict(face_connected_volume_regions=int(regions),layers=L,cells_per_layer=nc,
                  conformal_layer_interfaces=L-1,matched_faces_per_interface=nc,
                  internal_faces=len(a)*L+nc*(L-1),exterior_faces=2*nc,
                  nonmanifold_faces=0,unmatched_internal_faces=0,unused_points=0)
    return ycenter,result


def check_geometry(g):
    s = vtkCellSizeFilter()
    s.SetInputData(g)
    s.ComputeAreaOff()
    s.ComputeLengthOff()
    s.ComputeVertexCountOff()
    s.Update()
    vol = values(s.GetOutput().GetCellData().GetArray('Volume'))
    q = vtkMeshQuality()
    q.SetInputData(g)
    q.SetHexQualityMeasureToScaledJacobian()
    q.SetWedgeQualityMeasureToScaledJacobian()
    q.Update()
    jac = values(q.GetOutput().GetCellData().GetArray('Quality'))
    assert np.isfinite(vol).all() and vol.min()>0
    assert np.isfinite(jac).all() and jac.min()>0, (jac.min(), np.count_nonzero(jac<=0))
    return dict(minimum_cell_volume_mm3=float(vol.min()),minimum_scaled_jacobian=float(jac.min()))


def exterior(g, nc):
    s = vtkDataSetSurfaceFilter()
    s.SetInputData(g)
    s.Update()
    p = s.GetOutput()
    data = p.GetCellData()
    layer = values(data.GetArray('layer_index'))
    patch = values(data.GetArray('source_patch_id'))
    assert p.GetNumberOfPolys()==len(layer)==2*nc
    assert set(layer)=={1,25}
    names = p.GetFieldData().GetAbstractArray('physical_name_by_id')
    outer = next(i for i in range(names.GetNumberOfValues()) if names.GetValue(i)=='layer_top')
    data.AddArray(array(np.where(layer==1,patch,outer).astype(np.int32),'boundary_id'))
    data.SetActiveScalars('boundary_id')
    path = OUT/'hydrofoil_surface.vtp'
    write(vtkXMLPolyDataWriter,p,path)
    check = read(vtkXMLPolyDataReader,path)
    assert check.GetNumberOfCells()==check.GetNumberOfPolys()==2*nc
    for k in ('boundary_id','source_patch_id','layer_index'):
        assert np.array_equal(values(data.GetArray(k)), values(check.GetCellData().GetArray(k)))
    assert np.array_equal(values(check.GetPoints().GetData()),values(p.GetPoints().GetData()))
    for method in ('GetOffsetsArray','GetConnectivityArray'):
        assert np.array_equal(values(getattr(p.GetPolys(),method)()),values(getattr(check.GetPolys(),method)()))
    assert set(patch[layer==1])==set(range(1,47))
    assert np.array_equal(np.bincount(patch[layer==1]),np.bincount(patch[layer==25]))
    return dict(faces=int(len(layer)),points=p.GetNumberOfPoints(),true_inlet_faces=int(sum((layer==1)&(patch!=1))))


def partitions(g, ycenter, out=OUT, filename='hydrofoil_layers.pvtu'):
    count = g.GetNumberOfCells()
    nc = len(ycenter)
    npart = np.empty(nc,dtype=np.int32)
    for i,columns in enumerate(np.array_split(np.argsort(ycenter,kind='stable'),PIECES)):
        npart[columns] = i
    partition = np.tile(npart,count//nc)
    g.GetCellData().SetGlobalIds(array(np.arange(count,dtype=np.int64),'GlobalCellIds'))
    g.GetPointData().SetGlobalIds(array(np.arange(g.GetNumberOfPoints(),dtype=np.int64),'GlobalPointIds'))
    root = ET.Element('VTKFile',type='PUnstructuredGrid',version='0.1',byte_order='LittleEndian')
    pg = ET.SubElement(root,'PUnstructuredGrid',GhostLevel='0')
    for name, fields in [('PPointData',[('GlobalPointIds','Int64')]),
                         ('PCellData',[('GlobalCellIds','Int64'),('physical_id','Int32'),
                                       ('layer_index','Int32'),('source_patch_id','Int32')])]:
        node = ET.SubElement(pg,name,GlobalIds=fields[0][0])
        for field,typ in fields:
            ET.SubElement(node,'PDataArray',type=typ,Name=field)
    ET.SubElement(ET.SubElement(pg,'PPoints'),'PDataArray',type='Float64',NumberOfComponents='3',Name='Points')
    paths = []
    for i in range(PIECES):
        ids = np.flatnonzero(partition==i)
        # The Python wrapper accepts a contiguous vtkIdType array.
        extract = vtkExtractCells()
        extract.SetInputData(g)
        extract.SetCellIds(ids.astype(np.int64),len(ids))
        extract.AssumeSortedAndUniqueIdsOn()
        extract.PassThroughCellIdsOff()
        extract.Update()
        piece = extract.GetOutput()
        assert piece.GetNumberOfCells()==len(ids)
        path = out/'pieces'/f'span_{i+1:02}.vtu'
        write(vtkXMLUnstructuredGridWriter,piece,path)
        paths.append(path)
        ET.SubElement(pg,'Piece',Source='pieces/'+path.name)
    master = out/filename
    ET.indent(root)
    ET.ElementTree(root).write(master,encoding='utf-8',xml_declaration=True)
    return master,paths


def verify_partition(g, master, paths):
    # Map every piece's local connectivity back to the original global IDs,
    # checking ordered corners, coordinates, element types and all cell labels.
    source_xyz = values(g.GetPoints().GetData())
    con = values(g.GetCells().GetConnectivityArray())
    off = values(g.GetCells().GetOffsetsArray())
    types = values(g.GetCellTypes())
    seen = np.zeros(len(types),dtype=bool)
    for path in paths:
        p = read(vtkXMLUnstructuredGridReader,path)
        pt = values(p.GetPointData().GetGlobalIds())
        ids = values(p.GetCellData().GetGlobalIds())
        assert len(ids)==len(np.unique(ids)) and not seen[ids].any()
        seen[ids] = True
        assert np.array_equal(source_xyz[pt],values(p.GetPoints().GetData()))
        t = values(p.GetCellTypes())
        assert np.array_equal(types[ids],t)
        local = values(p.GetCells().GetConnectivityArray())
        offsets = values(p.GetCells().GetOffsetsArray())
        for code,width in ((13,6),(12,8)):
            rows = np.flatnonzero(t==code)
            positions = np.arange(width)
            assert np.array_equal(pt[local[offsets[rows,None]+positions]],con[off[ids[rows],None]+positions])
        for label in ('physical_id','source_patch_id','layer_index'):
            assert np.array_equal(values(p.GetCellData().GetArray(label)),values(g.GetCellData().GetArray(label))[ids])
        for label in ('physical_name_by_id','boundary_type_by_id'):
            a,b = [data.GetFieldData().GetAbstractArray(label) for data in (p,g)]
            assert a.GetNumberOfValues()==b.GetNumberOfValues()
            assert all(a.GetValue(i)==b.GetValue(i) for i in range(b.GetNumberOfValues()))
    assert seen.all()
    combined = read(vtkXMLPUnstructuredGridReader,master)
    assert combined.GetNumberOfCells()==len(types)
    clean = vtkStaticCleanUnstructuredGrid()
    clean.SetInputData(combined)
    clean.ToleranceIsAbsoluteOn()
    clean.SetAbsoluteTolerance(0.)
    clean.SetMergingArray('GlobalPointIds')
    clean.Update()
    welded = clean.GetOutput()
    assert welded.GetNumberOfPoints()==len(source_xyz) and welded.GetNumberOfCells()==len(types)
    checker = vtkConnectivityFilter()
    checker.SetInputData(welded)
    checker.SetExtractionModeToAllRegions()
    checker.Update()
    assert checker.GetNumberOfExtractedRegions()==1
    surface = vtkDataSetSurfaceFilter()
    surface.SetInputData(welded)
    surface.Update()
    assert surface.GetOutput().GetNumberOfCells()==2*(len(types)//25)
    return dict(pieces=len(paths),cells=int(seen.sum()),serialized_piece_points=combined.GetNumberOfPoints(),
                unique_points=welded.GetNumberOfPoints(),welded_regions=1,
                all_ordered_cell_vertices_and_labels_match_source=True)


def main():
    (OUT/'pieces').mkdir(exist_ok=True,parents=True)
    with SOURCE.open('rb') as source:
        digest = hashlib.file_digest(source,'sha256').hexdigest()
    g = read(vtkXMLUnstructuredGridReader,SOURCE)
    y,topo = topology(g)
    print('Topology',topo,flush=True)
    geom = check_geometry(g)
    print('Geometry',geom,flush=True)
    skin = exterior(g,len(y))
    master,paths = partitions(g,y)
    checked = verify_partition(g,master,paths)
    result = dict(source=SOURCE.name,source_sha256=digest,cells=g.GetNumberOfCells(),
                  points=g.GetNumberOfPoints(),topology=topo,geometry=geom,surface=skin,partition=checked)
    (OUT/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)

if __name__=='__main__':
    main()
