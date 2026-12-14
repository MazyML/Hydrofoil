"""Generate a preliminary hybrid OpenFOAM mesh for the ribbed NACA 0015."""
from pathlib import Path
import sys
import json
import math
import os

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/hydrofoil-mpl")
import numpy as np
import gmsh
from hydrofoil import naca_0015
from ribbed_hydrofoil import make_profile, RIB_X_MM, RIB_RADIUS_MM
from inlet_patches import DIAMETER_MM, NORMAL, Y_CENTERS

OUT = Path(__file__).resolve().parent


def build_body():
    occ = gmsh.model.occ
    _, _, arc, center, _, _ = make_profile()
    x, z = naca_0015(points=241)
    first, last = arc[0], arc[-1]
    points = {}
    def point(xz):
        key = tuple(np.round(xz, 12))
        if key not in points:
            points[key] = occ.addPoint(float(xz[0]), -100, float(xz[1]))
        return points[key]
    left = np.vstack((np.column_stack((x[x < first[0]], z[x < first[0]])), first))
    right = np.vstack((last, np.column_stack((x[x > last[0]], z[x > last[0]]))))
    lower = np.column_stack((x[::-1], -z[::-1]))
    top_mid = arc[len(arc)//2]
    curves = [occ.addSpline([point(v) for v in left]),
              occ.addCircleArc(point(first), point(center), point(top_mid)),
              occ.addCircleArc(point(top_mid), point(center), point(last)),
              occ.addSpline([point(v) for v in right]),
              occ.addLine(point(right[-1]), point(lower[0])),
              occ.addSpline([point(v) for v in lower])]
    loop = occ.addCurveLoop(curves)
    face = occ.addPlaneSurface([loop])
    ext = occ.extrude([(2, face)], 0, 200, 0)
    body = [tag for dim, tag in ext if dim == 3][0]
    occ.synchronize()
    bound = gmsh.model.getBoundary([(3, body)], oriented=False)
    rib = [(d, t) for d, t in bound if gmsh.model.getType(d, t) == "Cylinder"
           and occ.getCenterOfMass(d, t)[0] > center[0]]
    assert len(rib) == 1, rib
    yc = Y_CENTERS
    cutters = [(3, occ.addCylinder(center[0], float(y), center[1],
                                   *(2*RIB_RADIUS_MM*NORMAL), DIAMETER_MM/2)) for y in yc]
    patches, _ = occ.intersect(rib, cutters, removeObject=False, removeTool=True)
    assert len(patches) == 45 and all(d == 2 for d,t in patches), patches
    result, mapping = occ.fragment([(3, body)], patches)
    occ.synchronize()
    volumes = [tag for dim,tag in result if dim == 3]
    assert len(volumes) == 1, volumes
    body = volumes[0]
    boundaries = gmsh.model.getBoundary([(3,body)], oriented=False)
    inlet_tags = []
    area = math.pi*(DIAMETER_MM/2)**2
    for y in yc:
        candidates = [t for d,t in boundaries
                      if abs(occ.getCenterOfMass(d,t)[1]-y) < 0.01
                      and area <= occ.getMass(d,t) < 1.3*area]
        assert len(candidates) == 1, (y, candidates)
        inlet_tags.append(candidates[0])
    wall_tags = [t for d,t in boundaries if t not in inlet_tags]
    print(f"CAD: {len(wall_tags)} wall faces, {len(inlet_tags)} inlet faces", flush=True)
    gmsh.write(str(OUT / "foil_with_inlet_patches.brep"))
    return body, wall_tags, inlet_tags


def sizing(wall, inlets):
    f = gmsh.model.mesh.field
    distance = f.add("Distance")
    f.setNumbers(distance, "SurfacesList", wall + inlets)
    f.setNumber(distance, "Sampling", 100)
    body = f.add("Threshold")
    for name,value in {"InField":distance, "SizeMin":0.9, "SizeMax":45,
                       "DistMin":0, "DistMax":130}.items(): f.setNumber(body,name,value)
    distance_inlet = f.add("Distance")
    f.setNumbers(distance_inlet, "SurfacesList", inlets)
    f.setNumber(distance_inlet, "Sampling", 80)
    ports = f.add("Threshold")
    for name,value in {"InField":distance_inlet, "SizeMin":0.09, "SizeMax":1.0,
                       "DistMin":0.15, "DistMax":2.0, "StopAtDistMax":1}.items():
        f.setNumber(ports,name,value)
    rib = f.add("Box")
    margin = RIB_RADIUS_MM + 0.5
    for name,value in {"VIn":0.25, "VOut":100, "XMin":RIB_X_MM-margin,"XMax":RIB_X_MM+margin,
                       "YMin":-100.5,"YMax":100.5,"ZMin":6.6,"ZMax":9.6,
                       "Thickness":2}.items():f.setNumber(rib,name,value)
    wake = f.add("Box")
    for name,value in {"VIn":4, "VOut":45, "XMin":-20,"XMax":300,
                       "YMin":-130,"YMax":130,"ZMin":-30,"ZMax":70,
                       "Thickness":80}.items():f.setNumber(wake,name,value)
    minimum=f.add("Min")
    f.setNumbers(minimum,"FieldsList",[body,ports,rib,wake])
    f.setAsBackgroundMesh(minimum)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints",0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature",20)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary",0)
    gmsh.option.setNumber("Mesh.MeshSizeMin",0.07)
    gmsh.option.setNumber("Mesh.MeshSizeMax",45)
    return [body, ports, rib, wake]


def outer_box():
    geo = gmsh.model.geo
    coords=[(-200,-200,-100),(333.3333333333,-200,-100),(333.3333333333,200,-100),(-200,200,-100),
            (-200,-200,100),(333.3333333333,-200,100),(333.3333333333,200,100),(-200,200,100)]
    pts=[geo.addPoint(*p,45) for p in coords]
    edges={}
    def line(a,b):
        if (a,b) in edges:return edges[a,b]
        if (b,a) in edges:return -edges[b,a]
        edges[a,b]=geo.addLine(pts[a],pts[b])
        return edges[a,b]
    definitions={"water_inlet":[0,4,7,3], "water_outlet":[1,2,6,5],
                 "farfield_span_min":[0,1,5,4], "farfield_span_max":[3,7,6,2],
                 "farfield_bottom":[0,3,2,1], "farfield_top":[4,5,6,7]}
    surfaces={}
    for name,vertices in definitions.items():
        edges_loop=[line(a,b) for a,b in zip(vertices,vertices[1:]+vertices[:1])]
        surfaces[name]=geo.addPlaneSurface([geo.addCurveLoop(edges_loop)])
    return surfaces


def volume_mesh(body, wall, inlets, size_fields):
    # Limit extrusion near the two concave rib/foil junctions. Scalar view data
    # scales the shared extrusion normals, keeping adjacent layers conforming.
    node_tags,node_coords,_=gmsh.model.mesh.getNodes()
    coords=np.zeros((int(max(node_tags))+1,3))
    coords[node_tags]=np.asarray(node_coords).reshape(-1,3)
    triangle_nodes=[]
    for surface in wall+inlets:
        for kind,_,nodes in zip(*gmsh.model.mesh.getElements(2,surface)):
            assert kind==2
            triangle_nodes.append(np.asarray(nodes).reshape(-1,3))
    tri=coords[np.vstack(triangle_nodes)]
    _,_,arc,_,_,_=make_profile()
    distance=np.minimum(np.linalg.norm(tri[:,:,[0,2]]-arc[0],axis=2),
                        np.linalg.norm(tri[:,:,[0,2]]-arc[-1],axis=2))
    first_height=0.016
    growth=1.2
    nlayer=15
    heights=np.cumsum(first_height*growth**np.arange(nlayer)).tolist()
    # Limit physical displacement at the concave seams as the stack thickens.
    factors=np.minimum(1.0,(0.050+0.28*distance)/heights[-1])
    view=gmsh.view.add("Rib junction layer thickness limiter")
    values=np.column_stack((tri[:,:,0],tri[:,:,1],tri[:,:,2],factors))
    gmsh.view.addListData(view,"ST",len(tri),values.ravel().tolist())
    view_index=gmsh.view.getIndex(view)
    gmsh.model.occ.remove([(3,body)],recursive=False)
    gmsh.model.occ.synchronize()
    gmsh.option.setNumber("Geometry.ExtrudeReturnLateralEntities",0)
    extruded=gmsh.model.geo.extrudeBoundaryLayer([(2,t) for t in wall+inlets],
                                               [1]*nlayer,heights,True,False,view_index)
    tops=[tag for dim,tag in extruded if dim==2]
    layer_volumes=[tag for dim,tag in extruded if dim==3]
    assert len(tops)==len(wall+inlets)==len(layer_volumes)
    outer=outer_box()
    outer_loop=gmsh.model.geo.addSurfaceLoop(list(outer.values()))
    inner_loop=gmsh.model.geo.addSurfaceLoop(tops)
    fluid=gmsh.model.geo.addVolume([outer_loop,inner_loop])
    gmsh.model.geo.synchronize()
    patches={**{name:[tag] for name,tag in outer.items()},"hydrofoil_wall":wall,
             **{f"air_inlet_{i:03d}":[tag] for i,tag in enumerate(inlets,1)}}
    for i,(name,tags) in enumerate(patches.items(),1):
        gmsh.model.addPhysicalGroup(2,tags,i,name=name)
    gmsh.model.addPhysicalGroup(3,layer_volumes+[fluid],100,name="fluid")
    # Refine the tetrahedral core immediately outside the prism-layer tops.
    # Beyond the near-foil transition, let the body and wake fields set the size.
    transition_distance = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(transition_distance, "SurfacesList", tops)
    gmsh.model.mesh.field.setNumber(transition_distance, "Sampling", 80)
    transition_size = gmsh.model.mesh.field.add("Threshold")
    for name, value in {"InField": transition_distance, "SizeMin": 0.25,
                        "SizeMax": 4.0, "DistMin": 0.20, "DistMax": 3.0,
                        "StopAtDistMax": 1}.items():
        gmsh.model.mesh.field.setNumber(transition_size, name, value)
    fields = gmsh.model.mesh.field
    minimum = fields.add("Min")
    fields.setNumbers(minimum, "FieldsList", size_fields + [transition_size])
    fields.setAsBackgroundMesh(minimum)
    gmsh.model.mesh.generate(3)
    gmsh.model.mesh.removeDuplicateNodes()
    gmsh.option.setNumber("Mesh.Binary",1)
    gmsh.write(str(OUT/"fluid_volume_mm.msh"))
    stats={"patches":patches,"layer_volumes":layer_volumes,"core_volume":fluid,
           "first_layer_height_mm":first_height,"growth_ratio":growth,
           "layers":nlayer,"total_layer_height_mm":heights[-1],
           "rib_junction_minimum_thickness_scale":float(factors.min())}
    stats["gmsh_element_quality"]={}
    for kind,tags,nodes in zip(*gmsh.model.mesh.getElements(3)):
        quality=gmsh.model.mesh.getElementQualities(tags,"minSICN")
        det=gmsh.model.mesh.getElementQualities(tags,"minDetJac")
        assert min(det)>0,"Nonpositive volume element Jacobian"
        stats["gmsh_element_quality"][str(kind)]={
            "cells":len(tags),"minimum_SICN":float(min(quality)),
            "minimum_Jacobian_determinant_mm3":float(min(det))}
        print("VOLUME_ELEMENTS",kind,len(tags),"minSICN",min(quality),"minDetJac",min(det),flush=True)
        stats["gmsh_element_quality"][str(kind)].update({
            "SICN_p01":float(np.percentile(quality,1)),
            "SICN_p05":float(np.percentile(quality,5)),
            "SICN_median":float(np.median(quality)),
            "cells_below_SICN_0_01":int(np.count_nonzero(quality<0.01))})
    (OUT/"mesh_parameters.json").write_text(json.dumps(stats,indent=2))
    return patches


def main():
    gmsh.initialize()
    gmsh.model.add("ribbed_foil_cfd")
    gmsh.option.setNumber("General.NumThreads",4)
    gmsh.option.setNumber("Mesh.Algorithm",6)
    gmsh.option.setNumber("Mesh.Algorithm3D",10)
    gmsh.option.setNumber("Mesh.Optimize",1)
    body, wall, inlets = build_body()
    gmsh.model.mesh.setOutwardOrientation(body)
    size_fields=sizing(wall,inlets)
    for surface in inlets:
        gmsh.model.mesh.setAlgorithm(2,surface,5)
    gmsh.model.mesh.generate(2)
    gmsh.write(str(OUT / "surface_mesh.msh"))
    (OUT / "surface_tags.json").write_text(json.dumps({"body":body,"wall":wall,"inlets":inlets},indent=2))
    volume_mesh(body,wall,inlets,size_fields)
    gmsh.finalize()


if __name__ == "__main__":main()
