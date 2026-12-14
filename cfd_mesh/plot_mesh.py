"""Render the actual native OpenFOAM mesh section extracted by ParaView."""
from pathlib import Path
import json
import os
import sys
os.environ.setdefault("MPLCONFIGDIR","/tmp/hydrofoil-mpl")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from inlet_patches import make_inlet_profile

data=np.load(HERE/"midspan_section.npz")
points=data["points"][:,[0,2]]*1000
connectivity,offsets=data["connectivity"],data["offsets"]
polys=[points[connectivity[a:b]] for a,b in zip(offsets[:-1],offsets[1:])]
centers=np.array([p.mean(axis=0) for p in polys])
quality=json.loads((HERE/"mesh_quality.json").read_text())
layer_count=json.loads((HERE/"mesh_parameters.json").read_text())["layers"]
outline,_,arc,center,_,_=make_inlet_profile()
ink="#17334a"
plt.rcParams.update({"font.size":10,"font.family":"DejaVu Sans","text.color":ink,
                     "axes.labelcolor":ink,"xtick.color":ink,"ytick.color":ink})
fig=plt.figure(figsize=(14,10),facecolor="white")
fig.text(.07,.955,"OpenFOAM volume mesh",fontsize=25,weight="bold")
fig.text(.07,.914,
         f"{quality['cells']:,} cells · {layer_count} prism layers · 45 air-inlet patches · Centre-span section (y = 0)",
         fontsize=12)

def panel(bounds,position,title,lw,margin=0):
    xmin,xmax,zmin,zmax=bounds
    selected=(centers[:,0]>=xmin-margin)&(centers[:,0]<=xmax+margin)&(centers[:,1]>=zmin-margin)&(centers[:,1]<=zmax+margin)
    ax=fig.add_axes(position)
    ax.add_collection(PolyCollection([p for p,keep in zip(polys,selected) if keep],
                                     facecolors="white",edgecolors="#426c84",linewidths=lw))
    ax.fill(outline[:,0],outline[:,1],color="#d5eaf1",ec="#1684a7",lw=.8)
    ax.set(xlim=(xmin,xmax),ylim=(zmin,zmax),xlabel="x (mm)",ylabel="z (mm)")
    ax.set_aspect("equal")
    ax.set_title(title,loc="left",fontsize=12,weight="bold",pad=10)
    ax.spines[["top","right"]].set_visible(False)
    return ax

main=panel((-5,120,-15,23),(.07,.55,.87,.29),"Foil and near-wake refinement",.18,2)
main.annotate("",xy=(21,18),xytext=(1,15.189),arrowprops={"arrowstyle":"->","color":ink,"lw":1.4})
main.text(1,19,"5 m/s · 8° incidence",fontsize=10)
panel((-500,1100,-500,500),(.07,.12,.40,.34),"External fluid domain",.14,60)
detail=panel((43.1,48.4,6.1,9.6),(.55,.12,.39,.34),"Rib, inlet and prism-layer detail",.28,.4)
h=np.linspace(.5,1.5,101)
detail.plot(center[0]+np.sqrt(4-h*h),center[1]+h,color="#f4a52d",lw=3)
detail.annotate("Air inlet 023",xy=(center[0]+np.sqrt(3),center[1]+1),xytext=(46.3,9.25),
                fontsize=9,arrowprops={"arrowstyle":"->","color":ink})
fig.text(.07,.055,"Mesh coordinates are in metres; this preview labels distances in millimetres.",fontsize=10)
fig.text(.07,.03,"Preliminary mesh: verify with OpenFOAM checkMesh and assess y+ and mesh sensitivity after solving.",
         fontsize=9,color="#667789")
fig.savefig(HERE/"mesh_preview.png",dpi=180,facecolor="white")
plt.close(fig)
print("Saved mesh_preview.png")
