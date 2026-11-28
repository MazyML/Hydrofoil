"""Export the verified OpenFOAM volume in metres to a parallel VTK dataset."""
from pathlib import Path
import json
import re
import shutil
import numpy as np
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy as values
from vtkmodules.vtkCommonCore import vtkStringArray
from vtkmodules.vtkIOGeometry import vtkOpenFOAMReader
from vtkmodules.vtkIOXML import vtkXMLPUnstructuredGridReader, vtkXMLUnstructuredGridReader
from outer_box_mesh import OUT,HERE,load_stack
from export_stack_visualization import partitions,read


def foam_array(name,dtype,components=1):
    raw=(OUT/'constant/polyMesh'/name).read_bytes()
    start=re.search(rb'\n(\d+)\n\(',raw)
    return np.frombuffer(raw,dtype=dtype,count=components*int(start[1]),offset=start.end())


def fields():
    import re
    (OUT/'0').mkdir(exist_ok=True)
    changes={'farfield_span_min':'yMin','farfield_span_max':'yMax','farfield_bottom':'zMin','farfield_top':'zMax'}
    for p in (HERE.parent/'0').iterdir():
        if not p.is_file() or p.name.startswith('.'): continue
        data=p.read_text().replace('water_inlet','inlet').replace('water_outlet','outlet')
        for old,new in changes.items():
            data,num=re.subn(r'(?m)^    '+old+r'\s*\{[^{}]*\}',f'    {new}\n    {{\n        type            symmetryPlane;\n    }}',data)
            if num!=1: raise ValueError((p.name,old))
        assert set(re.findall(r'(?m)^\s*(air_inlet_\d{3})\s*\{',data))=={f'air_inlet_{i:03}' for i in range(1,46)}
        (OUT/'0'/p.name).write_text(data,newline='\n')
    for name in ('fvSolution','fvSchemes'):
        shutil.copyfile(HERE.parent/'system'/name,OUT/'system'/name)


def check_pieces(g,pieces):
    seen=np.zeros(g.GetNumberOfCells(),bool)
    x=values(g.GetPoints().GetData());o=values(g.GetCells().GetOffsetsArray());c=values(g.GetCells().GetConnectivityArray())
    types=values(g.GetCellTypes())
    for path in pieces:
        part=read(vtkXMLUnstructuredGridReader,path)
        cells=values(part.GetCellData().GetGlobalIds())
        pt=values(part.GetPointData().GetGlobalIds())
        assert not seen[cells].any() and len(cells)==len(np.unique(cells))
        seen[cells]=True
        assert np.array_equal(x[pt],values(part.GetPoints().GetData()))
        assert np.array_equal(types[cells],values(part.GetCellTypes()))
        for name in ('layer_index','physical_id','source_patch_id'):
            assert np.array_equal(values(g.GetCellData().GetArray(name))[cells],values(part.GetCellData().GetArray(name)))
        lo=values(part.GetCells().GetOffsetsArray());lc=values(part.GetCells().GetConnectivityArray())
        widths=np.diff(lo);assert np.array_equal(widths,o[cells+1]-o[cells])
        ix=np.repeat(o[cells]-lo[:-1],widths)+np.arange(len(lc))
        assert np.array_equal(c[ix],pt[lc])
        # Compare every ordered face of every general polyhedron, in global point IDs.
        flocs=g.GetPolyhedronFaceLocations();plocs=part.GetPolyhedronFaceLocations()
        if plocs is None:continue
        ao,ac=values(flocs.GetOffsetsArray()),values(flocs.GetConnectivityArray())
        po,pc=values(plocs.GetOffsetsArray()),values(plocs.GetConnectivityArray())
        w=np.diff(po);assert np.array_equal(w,ao[cells+1]-ao[cells])
        globalface=ac[np.repeat(ao[cells]-po[:-1],w)+np.arange(len(pc))]
        gf,pf=g.GetPolyhedronFaces(),part.GetPolyhedronFaces()
        gos,gcs=values(gf.GetOffsetsArray()),values(gf.GetConnectivityArray())
        pos,pcs=values(pf.GetOffsetsArray()),values(pf.GetConnectivityArray())
        w=pos[pc+1]-pos[pc];assert np.array_equal(w,gos[globalface+1]-gos[globalface])
        offs=np.r_[0,np.cumsum(w)[:-1]]
        ix=np.repeat(gos[globalface]-offs,w)+np.arange(w.sum())
        jx=np.repeat(pos[pc]-offs,w)+np.arange(w.sum())
        assert np.array_equal(gcs[ix],pt[pcs[jx]])
    assert seen.all()


def run():
    stats=json.loads((OUT/'quality.json').read_text())
    s,stack,base,labels=load_stack()
    r=vtkOpenFOAMReader();r.SetFileName(str(OUT/'hydrofoil.foam'));r.UpdateInformation()
    r.DisableAllPatchArrays();r.SetPatchArrayStatus('internalMesh',1);r.DisableAllCellArrays();r.Update()
    g=r.GetOutput().GetBlock(0)
    assert g.GetNumberOfCells()==stats['cells']
    xyz=foam_array('points','<f8',3).reshape(-1,3)
    assert np.array_equal(xyz.astype(np.float32),values(g.GetPoints().GetData()))
    assert np.array_equal(xyz[:len(stack)],stack/1000)
    g.GetPoints().SetData(numpy_to_vtk(xyz,deep=True))
    # OpenFOAM and the VTK reader preserve the original radial cell numbering.
    nc=stats['source_faces_per_layer'];nt=stats['cells'];nrad=25+stats['outer_rows']
    data={'physical_id':np.full(nt,48,dtype=np.int32),
          'layer_index':np.zeros(nt,dtype=np.int32),'source_patch_id':np.zeros(nt,dtype=np.int32)}
    data['layer_index'][:25*nc]=np.repeat(np.arange(1,26),nc)
    data['source_patch_id'][:nrad*nc]=np.tile(np.concatenate(labels),nrad)
    for name,v in data.items():
        arr=numpy_to_vtk(v,deep=True);arr.SetName(name);g.GetCellData().AddArray(arr)
    lookup=vtkStringArray();lookup.SetName('physical_name_by_id');lookup.SetNumberOfValues(56)
    for k,v in s.field_data.items():lookup.SetValue(int(v[0]),k)
    lookup.SetValue(48,'fluid')
    for i,k in enumerate(('inlet','outlet','yMin','yMax','zMin','zMax'),50):lookup.SetValue(i,k)
    g.GetFieldData().AddArray(lookup)
    # Verify the preserved cell vertex sets against the saved PVTU, allowing
    # OpenFOAM to rotate the local numbering of a hex or prism.
    off=values(g.GetCells().GetOffsetsArray());c=values(g.GetCells().GetConnectivityArray());n=len(s.points)
    for k in range(25):
        start=k*nc
        for f in base:
            ids=np.arange(start,start+len(f))
            expected=np.column_stack((f+k*n,f+(k+1)*n))
            assert np.array_equal(np.sort(c[off[ids,None]+np.arange(expected.shape[1])],axis=1),np.sort(expected,axis=1))
            start+=len(f)
    # Balanced spanwise pieces; the first corner is sufficient for partition indexing.
    y=xyz[c[off[:-1]],1]
    (OUT/'pieces').mkdir(exist_ok=True)
    master,pieces=partitions(g,y,OUT,'hydrofoil.pvtu')
    check_pieces(g,pieces)
    restored=read(vtkXMLPUnstructuredGridReader,master)
    assert restored.GetNumberOfCells()==nt and np.array_equal(g.GetBounds(),restored.GetBounds())
    types,counts=np.unique(values(g.GetCellTypes()),return_counts=True)
    names={10:'tetrahedra',12:'hexahedra',13:'prisms',14:'pyramids',42:'polyhedra'}
    all_counts={names[k]:int(v) for k,v in zip(types,counts)}
    outer=all_counts.copy()
    outer['hexahedra']-=25*len(base[1]);outer['prisms']-=25*len(base[0])
    stats.update(cell_types=all_counts,outer_cell_types=outer,pvtu_pieces=len(pieces),pvtu_connectivity_readback='passed')
    (OUT/'quality.json').write_text(json.dumps(stats,indent=2)+'\n')
    fields()
    print('Verified PVTU',all_counts,'outer',outer,flush=True)

if __name__=='__main__':run()
