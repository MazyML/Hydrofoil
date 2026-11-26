"""Independently load native polyMesh and extract a centre-span mesh section."""
from pathlib import Path
import json
import numpy as np
from vtkmodules.vtkIOGeometry import vtkOpenFOAMReader
from vtkmodules.vtkCommonDataModel import vtkPlane
from vtkmodules.vtkFiltersCore import vtkCutter, vtkConnectivityFilter
from vtkmodules.vtkFiltersVerdict import vtkCellSizeFilter
from vtkmodules.util.numpy_support import vtk_to_numpy

HERE=Path(__file__).resolve().parent
reader=vtkOpenFOAMReader()
reader.SetFileName(str(HERE/"openfoam_case"/"hydrofoil.foam"))
reader.UpdateInformation()
reader.EnableAllPatchArrays()
reader.Update()
output=reader.GetOutput()
leaves=[]
def visit(obj,name=""):
    if obj.IsA("vtkMultiBlockDataSet"):
        for i in range(obj.GetNumberOfBlocks()):
            block=obj.GetBlock(i)
            if block is not None:visit(block,f"{name}/{i}")
    elif hasattr(obj,"GetNumberOfCells"):
        leaves.append((name,obj))
visit(output)
assert leaves,"No mesh loaded"
name,fluid=max(leaves,key=lambda item:item[1].GetNumberOfCells())
expected=json.loads((HERE/"mesh_quality.json").read_text())
assert fluid.GetNumberOfCells()==expected["cells"],(fluid.GetNumberOfCells(),expected["cells"])
assert fluid.GetNumberOfPoints()==expected["points"]
assert len(leaves)==53,(len(leaves),[(n,o.GetNumberOfCells()) for n,o in leaves])
patch_cells=sorted(o.GetNumberOfCells() for n,o in leaves if o is not fluid)
assert patch_cells==sorted(p["nFaces"] for p in expected["patches"])
print("ParaView reader verified",fluid.GetNumberOfCells(),"volume cells and",len(leaves)-1,"boundary patches.",flush=True)
connected=vtkConnectivityFilter()
connected.SetInputData(fluid)
connected.SetExtractionModeToAllRegions()
connected.Update()
assert connected.GetNumberOfExtractedRegions()==1
sizes=vtkCellSizeFilter()
sizes.SetInputData(fluid)
sizes.ComputeVertexCountOff()
sizes.ComputeLengthOff()
sizes.ComputeAreaOff()
sizes.ComputeVolumeOn()
sizes.Update()
volumes=vtk_to_numpy(sizes.GetOutput().GetCellData().GetArray("Volume"))
assert np.all(volumes>0),f"VTK nonpositive volumes: {np.count_nonzero(volumes<=0)}"
print("Independent volume sum:",float(volumes.sum()),"m3; exporter sum:",expected["total_fluid_volume_m3"],flush=True)
# Reader precision and warped-prism decompositions can differ from the shared-
# face exporter. Allow a relative 1e-7 difference; require positive volumes in both.
relative_difference=abs(volumes.sum()-expected["total_fluid_volume_m3"])/expected["total_fluid_volume_m3"]
assert relative_difference<1e-7
plane=vtkPlane()
plane.SetOrigin(0,0,0)
plane.SetNormal(0,1,0)
cut=vtkCutter()
cut.SetInputData(fluid)
cut.SetCutFunction(plane)
cut.GenerateTrianglesOff()
cut.Update()
section=cut.GetOutput()
polys=section.GetPolys()
np.savez_compressed(HERE/"midspan_section.npz",
                    points=vtk_to_numpy(section.GetPoints().GetData()),
                    connectivity=vtk_to_numpy(polys.GetConnectivityArray()),
                    offsets=vtk_to_numpy(polys.GetOffsetsArray()))
report={"reader":"ParaView 6.1.1 vtkOpenFOAMReader","cells":fluid.GetNumberOfCells(),
        "points":fluid.GetNumberOfPoints(),"boundary_patches":len(leaves)-1,
        "midspan_section_cells":section.GetNumberOfCells(),"read_successful":True,
        "connected_fluid_regions":connected.GetNumberOfExtractedRegions(),
        "minimum_cell_volume_m3":float(volumes.min()),"total_fluid_volume_m3":float(volumes.sum()),
        "relative_volume_difference_from_shared_face_sum":float(relative_difference)}
(HERE/"paraview_verification.json").write_text(json.dumps(report,indent=2)+"\n")
print(report,flush=True)
