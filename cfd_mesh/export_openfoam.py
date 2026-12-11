"""Export the generated hybrid volume mesh as native OpenFOAM polyMesh."""
from pathlib import Path
import json
import math
import numpy as np
import meshio

OUT=Path(__file__).resolve().parent
CASE=OUT/"openfoam_case"
POLY=CASE/"constant"/"polyMesh"

FACE_DEFS={
    "tetra":[[0,2,1],[0,1,3],[1,2,3],[2,0,3]],
    "wedge":[[0,2,1],[3,4,5],[0,1,4,3],[1,2,5,4],[2,0,3,5]],
    "pyramid":[[0,3,2,1],[0,1,4],[1,2,4],[2,3,4],[3,0,4]],
    "hexahedron":[[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]],
}


def header(cls,name):
    return ('FoamFile\n{\n    version 2.0;\n    format ascii;\n'
            f'    class {cls};\n    location "constant/polyMesh";\n    object {name};\n}}\n\n')


def write_check_control_dict(path):
    path.write_text(
        "FoamFile\n{ version 2.0; format ascii; class dictionary; object controlDict; }\n"
        "application checkMesh;\nstartFrom startTime;\nstartTime 0;\nstopAt endTime;\nendTime 1;\n"
        "deltaT 1;\nwriteControl timeStep;\nwriteInterval 1;\nrunTimeModifiable true;\n")


def write_list(name,cls,rows,formatter):
    with (POLY/name).open("w") as handle:
        handle.write(header(cls,name)+f"{len(rows)}\n(\n")
        for start in range(0,len(rows),10000):
            handle.writelines(formatter(v)+"\n" for v in rows[start:start+10000])
        handle.write(")\n")


def main():
    mesh=meshio.read(OUT/"fluid_volume_mm.msh")
    points=mesh.points/1000.0
    volume_blocks={kind:[] for kind in FACE_DEFS}
    boundaries={}
    patch_names={int(data[0]):name for name,data in mesh.field_data.items() if int(data[1])==2}
    for block,physical in zip(mesh.cells,mesh.cell_data["gmsh:physical"]):
        if block.type in FACE_DEFS:
            volume_blocks[block.type].append(block.data)
        elif block.type in ("triangle","quad"):
            for face,group in zip(block.data,physical):
                key=tuple(sorted(int(v) for v in face))
                assert key not in boundaries,"Duplicate boundary face"
                boundaries[key]=int(group)
    volume_blocks={k:np.vstack(v) for k,v in volume_blocks.items() if v}
    ncell=sum(len(v) for v in volume_blocks.values())
    print("Exporting cells:",{k:len(v) for k,v in volume_blocks.items()},flush=True)
    cell_centers=np.vstack([points[cells].mean(axis=1) for cells in volume_blocks.values()])
    face_rows=[]
    cell_rows=[]
    offset=0
    for kind,cells in volume_blocks.items():
        for definition in FACE_DEFS[kind]:
            faces=np.full((len(cells),4),-1,dtype=np.int32)
            faces[:,:len(definition)]=cells[:,definition]
            face_rows.append(faces)
            cell_rows.append(np.arange(offset,offset+len(cells),dtype=np.int32))
        offset+=len(cells)
    face_rows=np.vstack(face_rows)
    cell_rows=np.concatenate(cell_rows)
    print("Matching shared faces:",len(face_rows),flush=True)
    keys=np.sort(face_rows,axis=1)
    unique,first,inverse,counts=np.unique(keys,axis=0,return_index=True,return_inverse=True,return_counts=True)
    assert np.all(counts<=2),"Non-manifold volume faces"
    faces=face_rows[first]
    owner=cell_rows[first].astype(np.int32)
    total=np.bincount(inverse,weights=cell_rows,minlength=len(first)).astype(np.int64)
    neighbour=np.where(counts==2,total-owner,-1).astype(np.int32)
    del face_rows,keys,first,total,inverse,cell_rows,unique
    internal=counts==2
    swap=internal & (owner>neighbour)
    owner[swap],neighbour[swap]=neighbour[swap].copy(),owner[swap].copy()
    nvertex=np.where(faces[:,3]<0,3,4)

    # Orient all face normals outward from their owner cells.
    xyz=points[np.maximum(faces,0)]
    centers=xyz[:,:3].sum(axis=1)
    quads=nvertex==4
    centers[quads]+=xyz[quads,3]
    centers/=nvertex[:,None]
    area=np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0])/2
    area[quads]+=np.cross(xyz[quads,2]-xyz[quads,0],xyz[quads,3]-xyz[quads,0])/2
    reverse=np.einsum("ij,ij->i",area,centers-cell_centers[owner])<0
    for n in (3,4):
        mask=reverse & (nvertex==n)
        faces[mask,:n]=faces[mask,:n][:,::-1]
    area[reverse]*=-1
    assert np.all(np.linalg.norm(area,axis=1)>0)
    labels=np.zeros(len(faces),dtype=np.int32)
    missing=[]
    for i in np.flatnonzero(~internal):
        key=tuple(sorted(int(v) for v in faces[i,:nvertex[i]]))
        if key not in boundaries: missing.append(key)
        else:labels[i]=boundaries[key]
    if missing:
        debug=np.array([points[list(f)].mean(axis=0) for f in missing])
        np.savez(OUT/"unlabelled_faces.npz",centers=debug,
                 triangles=np.array([points[list(f)] for f in missing],dtype=object))
        print("Unlabelled face centers range:",debug.min(axis=0),debug.max(axis=0),flush=True)
        print("Unlabelled first faces:",missing[:8],debug[:8],flush=True)
    assert not missing,f"Unlabelled external faces: {len(missing)}"
    assert np.count_nonzero(~internal)==len(boundaries)
    assert len([n for n in patch_names.values() if n.startswith("air_inlet_")])==45

    # Signed cell volumes computed from oriented triangular face contributions.
    xyz=points[np.maximum(faces,0)]
    volume_term=np.einsum("ij,ij->i",xyz[:,0],np.cross(xyz[:,1],xyz[:,2]))/6
    volume_term[quads]+=np.einsum("ij,ij->i",xyz[quads,0],np.cross(xyz[quads,2],xyz[quads,3]))/6
    volumes=np.bincount(owner,weights=volume_term,minlength=ncell)
    volumes-=np.bincount(neighbour[internal],weights=volume_term[internal],minlength=ncell)
    assert np.all(volumes>0),f"Non-positive cell volumes: {np.count_nonzero(volumes<=0)}"
    closure=np.zeros((ncell,3))
    for dim in range(3):
        closure[:,dim]=np.bincount(owner,weights=area[:,dim],minlength=ncell)
        closure[:,dim]-=np.bincount(neighbour[internal],weights=area[internal,dim],minlength=ncell)
    assert np.max(np.linalg.norm(closure,axis=1))<1e-10
    d=cell_centers[neighbour[internal]]-cell_centers[owner[internal]]
    sf=area[internal]
    cosine=np.einsum("ij,ij->i",d,sf)/(np.linalg.norm(d,axis=1)*np.linalg.norm(sf,axis=1))
    nonorth=np.degrees(np.arccos(np.clip(cosine,-1,1)))
    assert np.all(cosine>0),"Face normals do not point toward their neighbour cells"
    print("Volume range (m3):",float(volumes.min()),float(volumes.max()),flush=True)
    print("Non-orthogonality (deg), p50/p95/p99/max:",np.percentile(nonorth,[50,95,99,100]),flush=True)

    internal_ids=np.flatnonzero(internal)
    internal_ids=internal_ids[np.lexsort((neighbour[internal_ids],owner[internal_ids]))]
    order=[internal_ids]
    patch_report=[]
    start=len(internal_ids)
    for group,name in sorted(patch_names.items()):
        ids=np.flatnonzero(labels==group)
        assert len(ids)>0,(group,name)
        order.append(ids)
        patch_report.append({"name":name,"type":"wall" if name=="hydrofoil_wall" else "patch",
                             "nFaces":len(ids),"startFace":start,
                             "area_m2":float(np.linalg.norm(area[ids],axis=1).sum())})
        start+=len(ids)
    order=np.concatenate(order)
    assert len(order)==len(faces)
    faces,owner,neighbour=faces[order],owner[order],neighbour[order]
    # Drop unused standalone CAD/interpolation points from the exported mesh.
    used=np.unique(faces[faces>=0])
    mapping=np.full(len(points),-1,dtype=np.int32)
    mapping[used]=np.arange(len(used))
    faces=np.where(faces>=0,mapping[np.maximum(faces,0)],-1)
    points=points[used]
    POLY.mkdir(parents=True,exist_ok=True)
    write_list("points","vectorField",points,lambda p:"("+" ".join(f"{v:.12g}" for v in p)+")")
    write_list("faces","faceList",faces,lambda f:f"{sum(f>=0)}("+" ".join(str(v) for v in f if v>=0)+")")
    write_list("owner","labelList",owner,str)
    write_list("neighbour","labelList",neighbour[:len(internal_ids)],str)
    with (POLY/"boundary").open("w") as handle:
        handle.write(header("polyBoundaryMesh","boundary")+f"{len(patch_report)}\n(\n")
        for p in patch_report:
            handle.write(f"{p['name']}\n{{\n    type {p['type']};\n    nFaces {p['nFaces']};\n    startFace {p['startFace']};\n}}\n")
        handle.write(")\n")
    (CASE/"system").mkdir(exist_ok=True)
    write_check_control_dict(CASE/"system"/"controlDict")
    (CASE/"0").mkdir(exist_ok=True)
    (CASE/"hydrofoil.foam").touch()
    (CASE/"Allcheck").write_text("#!/bin/sh\nset -eu\ncd \"$(dirname \"$0\")\"\ncheckMesh -allTopology -allGeometry > log.checkMesh 2>&1\ncat log.checkMesh\n")
    (CASE/"Allcheck").chmod(0o755)
    result={"units":"m","points":len(points),"cells":ncell,"faces":len(faces),
            "internal_faces":len(internal_ids),"cell_types":{k:len(v) for k,v in volume_blocks.items()},
            "minimum_cell_volume_m3":float(volumes.min()),"total_fluid_volume_m3":float(volumes.sum()),
            "max_cell_area_closure_m2":float(np.linalg.norm(closure,axis=1).max()),
            "nonorthogonality_degrees":{"median":float(np.median(nonorth)),"p95":float(np.percentile(nonorth,95)),
                                          "p99":float(np.percentile(nonorth,99)),"max":float(nonorth.max())},
            "patches":patch_report,"openfoam_checkMesh_run":False,
            "speed_m_s":5.0,"angle_of_attack_deg":8.0,"reynolds_number":500000,
            "kinematic_viscosity_m2_s":1e-6,
            "freestream_velocity_m_s":[5*math.cos(math.radians(8)),0,5*math.sin(math.radians(8))]}
    (OUT/"mesh_quality.json").write_text(json.dumps(result,indent=2)+"\n")
    mesh.points/=1000.0
    mesh.point_data.clear()
    meshio.write(OUT/"fluid_volume.msh",mesh,file_format="gmsh22",binary=True)
    print(f"Saved native OpenFOAM mesh in {CASE}",flush=True)


if __name__=="__main__":main()
