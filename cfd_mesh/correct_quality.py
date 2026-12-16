"""Quality-corrected body-fitted hydrofoil case. All construction lengths are in mm."""
from pathlib import Path
import json
import shutil
import numpy as np
import gmsh
from scipy.optimize import root
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from mesh_quad_surface import load_geometry, end_outline
from mesh_layer_stack import Panel
from mesh_first_layer import norm, dot, face_geometry, HERE
import outer_box_mesh as foam
from outer_box_mesh import Faces, edges_of

CASE=HERE/'quality_25'
CACHE=HERE/'__pycache__'
PITCH=200/45
YS=np.sort(np.r_[np.linspace(-100,100,91),-99.72,-100+PITCH/4,100-PITCH/4,99.72])
NY=len(YS)-1
# Keep the original first height and total displacement. Spread the early
# through-thickness growth over both sides of each 2:1 face transition.
from scipy.optimize import brentq
EARLY=np.array([.008,.019,.042,.079,.102,.113,.123,.138,.150,.163,.170,.175,.180,.185])
TOTAL=.04*(1.2**25-1)
# Give the last spanwise transition enough height to keep face angles below 70 degrees.
ratio=brentq(lambda r: EARLY.sum()+sum(.19*r**np.arange(11))-TOTAL,1.,1.1)
HEIGHTS=np.r_[0.,np.cumsum(np.r_[EARLY,.19*ratio**np.arange(11)])]
TRANSITIONS=(4,8,12,15)
I=np.int32


class Profile:
    def __init__(self, *, upper_size_mm=None):
        src,spec=load_geometry(HERE.parent/'naca_0015_45_inlets.zip')
        self.ports=spec['inlets']
        self.port_radius=spec['inlet_diameter_mm']/2
        nx,_,nz=spec['projection_axis']
        self.port_angle=np.arctan2(nz,nx)
        p=end_outline(src)[:,[0,2]]
        t=np.roll(p,-1,axis=0)-p;t/=norm(t)[:,None]
        a,b,u,l=np.flatnonzero(dot(t,np.roll(t,1,axis=0))<np.cos(np.pi/4))
        self.center=(p[a]+p[b])/2
        self.radius=norm(p[a]-self.center)
        self.angle=np.arctan2(*(p[a]-self.center)[::-1])
        ang=self.angle-np.linspace(0,np.pi,513)
        arc=self.center+self.radius*np.column_stack((np.cos(ang),np.sin(ang)))
        self.pan=[Panel(poly) for poly in (p[:a+1],arc,p[b:u+1],p[u:l+1],np.vstack([p[l:],p[0]]))]
        self.edge=[];self.panel=[];self.start=[];self.end=[]
        for k,curve in enumerate(self.pan):
            ss=np.linspace(0,curve.length,4001)
            if k==1:
                self.arc_scale=curve.length/np.pi
                self.port_s=(self.angle-self.port_angle)*self.arc_scale
                self.half_arc=self.arc_scale*np.arcsin(self.port_radius/self.radius)
                lo,hi=self.port_s-self.half_arc,self.port_s+self.half_arc
                assert 0 < lo < hi < curve.length
                # Allocate intervals around the rim in proportion to arc length.
                before,across,after=np.maximum(1,np.rint(np.diff([0,lo,hi,curve.length])/.5).astype(int))
                knots=np.r_[np.linspace(0,lo,before+1),np.linspace(lo,hi,across+1)[1:],
                            np.linspace(hi,curve.length,after+1)[1:]]
                self.rib_u0=len(self.panel)
                self.rib_intervals=len(knots)-1
                self.port_u0=self.rib_u0+before
                self.port_u1=self.port_u0+across
            elif k==3:knots=np.linspace(0,curve.length,4)
            else:
                x=curve.at(ss,0)[:,0]
                size=np.minimum.reduce([np.full(len(x),1.41),.30+.27*np.maximum(x,0),
                           .49+.23*np.maximum(100-x,0),.63+.27*np.abs(x-self.center[0])])
                # The two upper panels flank the independently meshed rib.
                if upper_size_mm is not None and k in (0,2):
                    size=np.minimum(size,upper_size_mm)
                cum=np.r_[0,np.cumsum(np.diff(ss)*.5*(1/size[:-1]+1/size[1:]))]
                knots=np.interp(np.linspace(0,cum[-1],int(np.ceil(cum[-1]))+1),cum,ss)
            self.panel.extend([k]*(len(knots)-1));self.start.extend(knots[:-1]);self.end.extend(knots[1:])
        self.panel=np.array(self.panel);self.start=np.array(self.start);self.end=np.array(self.end)
        self.m=len(self.panel)

    def side(self,u,y,h,*,expand_tips=True):
        u=u%self.m;j=np.floor(u).astype(int);frac=u-j
        s=(1-frac)*self.start[j]+frac*self.end[j]
        k=self.panel[j]
        result=np.zeros((len(u),3))
        yc=-100+(np.minimum(44,np.maximum(0,np.floor((y+100)/PITCH)))+.5)*PITCH
        yy=y.copy()
        rib=(k==1)|(k==2)
        if np.any(rib):
            # Use coordinates in the tangent plane at the port center. Extend
            # the spanwise displacement across the nearby rib/foil junction.
            length=self.pan[1].length
            on_arc=k[rib]==1
            sr=np.where(on_arc,s[rib],length+s[rib])
            Y=(y[rib]-yc[rib])/(PITCH/4)
            Z=(self.port_s-sr)/self.half_arc
            a,b=np.clip(Y,-1,1),np.clip(Z,-1,1)
            polar=np.maximum(abs(a),abs(b))/np.maximum(np.hypot(a,b),1e-30)
            blend=np.clip(2-abs(Y),0,1)
            if not expand_tips:
                # The physical inlet rims end inside |y| < 98.89 parametric mm.
                # Remove the far-field port warp before the wall-aligned rows.
                blend*=np.clip((99.32-abs(y[rib]))/(99.32-98.89),0,1)
            fade=max(0,1-h/2.)**2
            # At the lower rim, spread the remaining spanwise shift across
            # the foil so the first coarsening layer stays smooth at the walls.
            span_weight=np.clip(2-abs(Z),0,1)
            junction_weight=max(0,2-(length-self.port_s)/self.half_arc)
            span_weight[~on_arc]=junction_weight*np.clip(1-(sr[~on_arc]-length)/1.2,0,1)
            yy[rib]+=fade*blend*span_weight*(self.port_radius*a*polar-PITCH/4*a)
            target=self.arc_scale*np.arcsin(self.port_radius*b*polar/self.radius)
            tail=(length-sr)/(length-self.port_s-self.half_arc)
            sr+=fade*blend*np.clip(np.minimum(2-Z,tail),0,1)*(self.half_arc*b-target)
            # Return to uniform arc spacing in the outer layers.
            regular=(u[rib]-self.rib_u0)*length/self.rib_intervals
            s[rib]=np.where(on_arc,sr+min(h/2,1)*(regular-sr),s[rib])
        start=np.zeros(5);end=np.array([p.length for p in self.pan])
        if h:
            for i in range(4):
                left,right=self.pan[i:i+2]
                fun=lambda v:left.at(v[0],h)-right.at(v[1],h)
                hit=root(fun,[left.length,0])
                assert norm(fun(hit.x))<1e-7
                end[i],start[i+1]=hit.x
        for i,p in enumerate(self.pan):
            mask=k==i
            si=s[mask];t=si/p.length;decay=min(5,p.length*.5)
            mapped=si+start[i]*(1-t)*np.exp(-si/decay)+(end[i]-p.length)*t*np.exp(-(p.length-si)/decay)
            result[np.ix_(mask,[0,2])]=p.at(mapped,h)
        # Expand the span near the tips. A uniform far-ring parameterization
        # keeps the outer 2D mesh exactly conformal to the end of the layers.
        result[:,1]=yy+h*np.sign(yy)*np.exp((abs(yy)-100)/5) if expand_tips else yy
        return result


def planar(loops, size, recombine=False, *, size_callback=None):
    gmsh.clear();gmsh.model.add('cross_section')
    wires=[]
    for ring in loops:
        nodes=[gmsh.model.geo.addPoint(float(x),float(z),0) for x,z in ring]
        lines=[gmsh.model.geo.addLine(a,b) for a,b in zip(nodes,nodes[1:]+nodes[:1])]
        wires.append(gmsh.model.geo.addCurveLoop(lines,reorient=True))
        for line in lines:gmsh.model.geo.mesh.setTransfiniteCurve(line,2)
    tag=gmsh.model.geo.addPlaneSurface(wires);gmsh.model.geo.synchronize()
    gmsh.option.setNumber('Mesh.Algorithm',6);gmsh.option.setNumber('Mesh.MeshSizeMax',size)
    gmsh.option.setNumber('Mesh.MeshSizeExtendFromBoundary',1)
    if recombine:gmsh.model.mesh.setRecombine(2,tag)
    # gmsh.clear() discards callbacks registered on the previous model.
    if size_callback is not None:
        gmsh.model.mesh.setSizeCallback(size_callback)
    try:
        gmsh.model.mesh.generate(2)
    finally:
        if size_callback is not None:
            gmsh.model.mesh.removeSizeCallback()
    tags,coords,_=gmsh.model.mesh.getNodes();p=coords.reshape(-1,3)[:,:2].copy()
    remap=np.zeros(int(tags.max())+1,I);remap[tags]=np.arange(len(tags))
    cells={}
    for typ,_,verts in zip(*gmsh.model.mesh.getElements(2,tag)):
        width={2:3,3:4}[typ];f=remap[verts].reshape(-1,width)
        cross=np.cross(np.pad(p[f[:,1]]-p[f[:,0]],((0,0),(0,1))),np.pad(p[f[:,-1]]-p[f[:,0]],((0,0),(0,1))))[:,2]
        f[cross<0]=f[cross<0,::-1];cells[width]=f
    return p,cells


class Surface:
    def __init__(self,profile):
        self.profile=profile;m=profile.m
        u,y=np.meshgrid(np.arange(m),YS,indexing='xy')
        u=u.ravel().astype(float);y=y.ravel()
        xyz=profile.side(u,y,.85)
        xyz[:,1]=y
        # The tips have no port cut, including at both ends of the parameter grid.
        ring=xyz[:m][:,[0,2]]
        cp,cc=planar([ring],1.45);tri=cc[3]
        d,idx=cKDTree(cp).query(ring);assert d.max()<1e-7
        interior=np.setdiff1d(np.arange(len(cp)),idx)
        alltri=[]
        for sign in (-1,1):
            rem=np.empty(len(cp),I);rem[idx]=np.arange(m)+(0 if sign==-1 else NY*m)
            rem[interior]=len(xyz)+np.arange(len(interior))
            xx=cp[interior];xyz=np.vstack((xyz,np.column_stack((xx[:,0],np.full(len(xx),100*sign),xx[:,1]))))
            u=np.r_[u,np.full(len(xx),-1.)];y=np.r_[y,np.full(len(xx),100.*sign)]
            alltri.append(rem[tri if sign==-1 else tri[:,::-1]])
        i=np.arange(NY*m,dtype=I);j=(i//m)*m+(i+1)%m
        quad=np.column_stack((i,j,j+m,i+m))
        self.levels=[]
        faces=[np.vstack(alltri),quad]
        for typ in ('span','chord','span','chord',None):
            level=dict(xyz=xyz,u=u,y=y,faces=faces,split=typ)
            self.levels.append(level)
            if typ is None:break
            t,q=faces
            # Every quad retains the ordering (s,y), including its children.
            if typ=='span':
                subdivision=([],[1,3])
            else:subdivision=([0,1,2],[0,2])
            raw=[];shapes=[]
            for f,which in zip(faces,subdivision):
                v=np.stack([f[:,[j,(j+1)%f.shape[1]]] for j in which],axis=1) if which else np.empty((len(f),0,2),I)
                shapes.append(v.shape[:2]);raw.append(v.reshape(-1,2))
            e,inv=np.unique(np.sort(np.vstack(raw),axis=1),axis=0,return_inverse=True)
            mids=[];k=0
            for f,which,shape in zip(faces,subdivision,shapes):
                mps=np.full(f.shape,-1,I);sz=np.prod(shape)
                mps[:,which]=len(xyz)+inv[k:k+sz].reshape(shape);k+=sz;mids.append(mps)
            a,b=e.T;newxyz=(xyz[a]+xyz[b])/2
            is_side=np.zeros(len(e),bool);is_side[mids[1][mids[1]>=0]-len(xyz)]=True
            ue=u[a]+((u[b]-u[a]+m/2)%m-m/2)/2
            ue=np.where(is_side,ue%m,-1)
            level['edge']=e;level['mid']=mids
            mt,mq=mids
            if typ=='span':
                tri=t
                quads=np.stack((np.column_stack((q[:,0],q[:,1],mq[:,1],mq[:,3])),
                                np.column_stack((mq[:,3],mq[:,1],q[:,2],q[:,3]))),axis=1).reshape(-1,4)
            else:
                tri=np.stack((np.column_stack((t[:,0],mt[:,0],mt[:,2])),np.column_stack((mt[:,0],t[:,1],mt[:,1])),
                              np.column_stack((mt[:,2],mt[:,1],t[:,2])),mt),axis=1).reshape(-1,3)
                quads=np.stack((np.column_stack((q[:,0],mq[:,0],mq[:,2],q[:,3])),
                                np.column_stack((mq[:,0],q[:,1],q[:,2],mq[:,2]))),axis=1).reshape(-1,4)
            xyz=np.vstack((xyz,newxyz));u=np.r_[u,ue];y=np.r_[y,(y[a]+y[b])/2]
            faces=[tri,quads]
        # Harmonic extension of perimeter displacement onto the cap interiors.
        for level in self.levels:
            tri=level['faces'][0];x=level['xyz'];u=level['u'];cap=np.unique(tri)
            inner=cap[u[cap]<0];bound=cap[u[cap]>=0]
            edges=np.unique(np.sort(np.vstack([tri[:,[i,(i+1)%3]] for i in range(3)]),axis=1),axis=0)
            a,b=np.vstack((edges,edges[:,::-1])).T
            w=1/np.maximum(norm(x[a]-x[b]),1e-9)**2
            adj=coo_matrix((w,(a,b)),shape=(len(x),len(x))).tocsr()
            lap=diags(np.asarray(adj.sum(1)).ravel())-adj
            level.update(inner=inner,bound=bound,solve=splu(lap[inner][:,inner].tocsc()),coupling=adj[inner][:,bound])

    def ring(self,level,h):
        lev=self.levels[level];x=lev['xyz'].copy()
        side=lev['u']>=0
        x[side]=self.profile.side(lev['u'][side],lev['y'][side],h)
        i,b=lev['inner'],lev['bound']
        delta=x[b]-lev['xyz'][b]
        x[i]+=lev['solve'].solve(lev['coupling']@delta)
        return x

from export_openfoam import FACE_DEFS
from collections import defaultdict

class Mesh:
    def __init__(self):
        self.points=[]; self.npoint=0; self.ncell=0
        self.raw=defaultdict(list);self.owners=defaultdict(list)
        self.layer=[];self.patch=[]
    def vertices(self,x):
        ids=np.arange(self.npoint,self.npoint+len(x),dtype=I)
        self.points.append(x);self.npoint+=len(x)
        return ids
    def cells(self,n,layer=0,patch=0):
        own=np.arange(self.ncell,self.ncell+n,dtype=I);self.ncell+=n
        self.layer.append(np.full(n,layer,I));self.patch.append(np.broadcast_to(patch,(n,)).astype(I))
        return own
    def faces(self,f,o):
        self.raw[f.shape[1]].append(np.ascontiguousarray(f,dtype=I));self.owners[f.shape[1]].append(o)
    def elements(self,kind,con,layer=0,patch=0):
        own=self.cells(len(con),layer,patch)
        for idx in FACE_DEFS[kind]:self.faces(con[:,idx],own)
    def finish(self,wall,wall_ids,*,case=CASE,id_file=CACHE/"correct_ids.npz",attached=False):
        xyz=np.vstack(self.points)
        faces=Faces();surfaces=[]
        for width in self.raw:
            f=np.vstack(self.raw[width]);o=np.concatenate(self.owners[width]);self.raw[width].clear();self.owners[width].clear()
            keys=np.ascontiguousarray(np.sort(f,axis=1)).view(f'V{4*width}').ravel()
            order=np.argsort(keys);same=keys[order[1:]]==keys[order[:-1]]
            assert not np.any(same[1:]&same[:-1]),'Nonmanifold faces'
            a,b=order[:-1][same],order[1:][same];faces.add(f[a],o[a],o[b])
            ext=order[~(np.r_[same,False]|np.r_[False,same])]
            if not len(ext):continue
            e=f[ext];patch=np.zeros(len(e),I)
            body=np.all(e<len(self.points[0]),axis=1)
            if body.any():
                kind=0 if width==3 else 1
                source=np.ascontiguousarray(np.sort(wall[kind],axis=1)).view(f'V{4*width}').ravel()
                idx=np.argsort(source);found=idx[np.searchsorted(source[idx],keys[ext[body]])]
                assert np.array_equal(source[found],keys[ext[body]])
                patch[body]=wall_ids[kind][found]
            for j,(lg,hg) in enumerate(zip(foam.LOW,foam.HIGH)):
                if attached and j==1:lg,hg=-100.,100.
                for k,g in enumerate((lg,hg)):
                    match=np.all(abs(xyz[e,j]-g)<1e-7,axis=1)
                    patch[match]=50+2*j+k
            assert np.all(patch),f'Unpaired internal faces at {xyz[e[patch==0][0]].mean(0)}'
            faces.add(e,o[ext],-1,patch)
        names={1:('hydrofoil_wall','wall'),**{k+1:(f'air_inlet_{k:03}','patch') for k in range(1,46)}}
        for i,name in enumerate(('inlet','outlet','yMin','yMax','zMin','zMax'),50):
            names[i]=(name,'patch' if i<52 else 'symmetryPlane')
        if attached:
            names[52],names[53]=('yMin','wall'),('yMax','wall')
        foam.OUT=case
        foam.write_foam(xyz,faces,names)
        np.savez(id_file,layer=np.concatenate(self.layer),patch=np.concatenate(self.patch))


def labels(profile,lev):
    tri,quad=lev['faces']
    u=lev['u'][quad];u=(u[:,0]+((u-u[:,0,None]+profile.m/2)%profile.m-profile.m/2).mean(1))%profile.m
    y=lev['y'][quad].mean(1)
    port=np.clip(np.floor((y+100)/PITCH).astype(I),0,44)
    center=-100+(port+.5)*PITCH
    inside=(u>profile.port_u0)&(u<profile.port_u1)&(abs(y-center)<PITCH/4)
    return [np.ones(len(tri),I),np.where(inside,2+port,1).astype(I)]


def modify_coarsening_front(x,prev,coarse,thickness):
    # End the fine rows on a gently faceted inward-convex front. A coarse
    # cell then has four distinct lower face planes, with full shared edges.
    dr=x-prev;dr/=np.maximum(norm(dr),1e-12)[:,None]
    e=coarse['edge'];start=len(coarse['u']);idx=start+np.arange(len(e))
    dip=.48*thickness
    x[idx]=x[e].mean(1)-dip*dr[idx]



def layer_stack(m,surf):
    levels=surf.levels
    wall=levels[4]['faces'];wall_ids=labels(surf.profile,levels[4])
    assert len(np.unique(np.concatenate(wall_ids)))==46
    x=surf.ring(4,0);prev=m.vertices(x);prev_lv=4
    for k in range(1,26):
        lv=sum(k<=j for j in TRANSITIONS)
        lev=levels[lv];y=surf.ring(lv,HEIGHTS[k])
        if k in TRANSITIONS:
            modify_coarsening_front(y,x,levels[lv-1],HEIGHTS[k]-HEIGHTS[k-1])
        cur=m.vertices(y)
        for kind,f,tag in zip(('wedge','hexahedron'),lev['faces'],labels(surf.profile,lev)):
            if not len(f):continue
            if lv==prev_lv:
                m.elements(kind,np.column_stack((prev[f],cur[f])),k,tag)
            else:
                ix=0 if kind=='wedge' else 1
                mid=lev['mid'][ix]
                children=levels[prev_lv]['faces'][ix].reshape(len(f),-1,f.shape[1])
                own=m.cells(len(f),k,tag)
                for j in range(children.shape[1]):m.faces(prev[children[:,j,::-1]],own)
                m.faces(cur[f],own)
                for j in range(f.shape[1]):
                    a,b=f[:,j],f[:,(j+1)%f.shape[1]]
                    if mid[0,j]>=0:m.faces(np.column_stack((prev[a],prev[mid[:,j]],prev[b],cur[b],cur[a])),own)
                    else:m.faces(np.column_stack((prev[a],prev[b],cur[b],cur[a])),own)
        x=y;prev=cur;prev_lv=lv
    return x,prev,wall,wall_ids


def boundary_box():
    xs=np.array([-100,-80,-60,-40,-22,-8,4,16,32,50,68,86,104,124,146,170,196,222,248,274,300.])
    zs=np.array([-100,-80,-61,-44,-30,-19,-11,-5,0,5,11,19,30,44,61,80,100.])
    return np.vstack((np.column_stack((xs,np.full(len(xs),-100))),np.column_stack((np.full(len(zs)-1,300),zs[1:])),
                    np.column_stack((xs[-2::-1],np.full(len(xs)-1,100))),np.column_stack((np.full(len(zs)-2,-100),zs[-2:0:-1]))))


def outer_section(ring, *, size_limit=None):
    exterior=boundary_box();origin=np.array([100.,0.]);box=origin+(exterior-origin)*[.94,.88];tree=cKDTree(ring)
    def size(dim,tag,xx,zz,_z,lc):
        distance=tree.query([xx,zz])[0]
        wake=3.6+.045*max(0,xx-100)+.48*max(0,abs(zz)-5) if xx>95 else 24
        target=min(15.,1.25+.37*distance,wake)
        return target if size_limit is None else min(target,size_limit(xx,zz))
    pts,faces=planar([box,ring],15.,True,size_callback=size)
    dist,pid=cKDTree(pts).query(ring);assert max(dist)<1e-7
    f3=faces.get(3,np.empty((0,3),I));f4=faces.get(4,np.empty((0,4),I))
    d,inner=cKDTree(pts).query(box);assert max(d)<1e-7
    outer=len(pts)+np.arange(len(box));pts=np.vstack((pts,exterior))
    f4=np.vstack((f4,np.column_stack((inner,outer,np.roll(outer,-1),np.roll(inner,-1)))))
    # Keep convex, well-shaped quads. Split a concave recombination along its interior diagonal.
    if len(f4):
        v=pts[f4];sides=np.roll(v,-1,axis=1)-v
        aft=np.roll(sides,1,axis=1)
        corner=aft[:,:,0]*sides[:,:,1]-aft[:,:,1]*sides[:,:,0]
        sine=corner/(norm(aft)*norm(sides))
        bad=sine.min(1)<.3
        if bad.any():
            sel=f4[bad].copy();first=sine[bad].argmin(1);sel=np.take_along_axis(sel,(np.arange(4)[None,:]+first[:,None])%4,axis=1)
            f3=np.vstack([f3,sel[:,[0,1,2]],sel[:,[0,2,3]]]);f4=f4[~bad]
    return pts,pid,f3,f4


def outer_volume(m,surf,x,front):
    n=surf.profile.m
    ring=x[:n][:,[0,2]]
    pts,pid,f3,f4=outer_section(ring)
    ycent=x[:n*(NY+1):n,1];end=ycent[-1]
    ext=[end];step=.85
    while ext[-1]+2*step<200:ext.append(ext[-1]+step);step=min(4.8,step*1.2)
    ext.append(200.)
    ys=np.r_[-np.array(ext[:0:-1]),ycent,ext[1:]]
    ic=len(ext)-1
    captri=surf.levels[0]['faces'][0]
    previous=None;cap_prev=None
    for j,yy in enumerate(ys):
        core=ic<=j<=ic+NY
        ids=np.full(len(pts),-1,I)
        if core:ids[pid]=front[(j-ic)*n:(j-ic+1)*n]
        missing=ids<0
        pp=pts[missing]
        distance=cKDTree(ring).query(pp)[0]
        far=-end+2*end*(j-ic)/NY if core else yy
        local_y=far+(yy-far)*np.exp(-(distance/10)**2)
        ids[missing]=m.vertices(np.column_stack((pp[:,0],local_y,pp[:,1])))
        if previous is not None:
            for f,kind in ((f3,'wedge'),(f4,'hexahedron')):
                # CCW xy in the section (x,z) has normal -y.
                if len(f):m.elements(kind,np.column_stack((previous[f[:,::-1]],ids[f[:,::-1]])))
        if j<=ic or j>=ic+NY:
            sign=-1 if j<=ic else 1
            t=captri[(surf.levels[0]['y'][captri[:,0]]*sign)>0]
            used=np.unique(t);mapcap=np.full(len(x),-1,I)
            if core:mapcap[used]=front[used]
            else:
                boundary=np.arange(n)+(0 if sign<0 else NY*n)
                mapcap[boundary]=ids[pid]
                inner=used[mapcap[used]<0]
                pp=x[inner].copy();pp[:,1]=yy;mapcap[inner]=m.vertices(pp)
            if j>0 and j!=ic+NY:
                orient=t[:,::-1] if sign==-1 else t
                m.elements('wedge',np.column_stack((cap_prev[orient],mapcap[orient])))
            cap_prev=mapcap
        previous=ids
    print('Outer section',len(f3),'triangles',len(f4),'quads',flush=True)


def build():
    CACHE.mkdir(exist_ok=True)
    gmsh.initialize();gmsh.option.setNumber('General.Terminal',0)
    try:
        prof=Profile();surf=Surface(prof);m=Mesh()
        x,front,wall,ids=layer_stack(m,surf)
        nl=m.ncell
        print('Layer stack',nl,'cells',flush=True)
        outer_volume(m,surf,x,front)
        print('Matching',m.ncell,'cells',flush=True)
        m.finish(wall,ids)
        shutil.copytree(HERE/'complete_25/0',CASE/'0',dirs_exist_ok=True)
        stats=dict(cells=m.ncell,layer_cells=nl,first_layer_mm=.008,nominal_original_growth=1.2,
                   heights_mm=np.diff(HEIGHTS).tolist(),total_layer_thickness_mm=HEIGHTS[-1],
                   wall_patch_faces=np.bincount(np.concatenate(ids)).tolist())
        (CASE/'quality.json').write_text(json.dumps(stats,indent=2)+'\n')
    finally:gmsh.finalize()

def export_pvtu(case=CASE,id_file=CACHE/"correct_ids.npz"):
    import export_outer_view as view
    from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
    from vtkmodules.vtkCommonCore import vtkStringArray
    from vtkmodules.vtkIOGeometry import vtkOpenFOAMReader
    from vtkmodules.vtkIOXML import vtkXMLPUnstructuredGridReader
    view.OUT=case
    stats=json.loads((case/'quality.json').read_text())
    r=vtkOpenFOAMReader();r.SetFileName(str(case/'hydrofoil.foam'));r.UpdateInformation()
    r.DisableAllPatchArrays();r.SetPatchArrayStatus('internalMesh',1);r.DisableAllCellArrays();r.Update()
    grid=r.GetOutput().GetBlock(0)
    assert grid.GetNumberOfCells()==stats['cells']
    xyz=view.foam_array('points','<f8',3).reshape(-1,3)
    assert np.array_equal(xyz.astype(np.float32),vtk_to_numpy(grid.GetPoints().GetData()))
    grid.GetPoints().SetData(numpy_to_vtk(xyz,deep=True))
    ids=np.load(id_file)
    for key,arr in [('layer_index',ids['layer']),('source_patch_id',ids['patch']),
                    ('physical_id',np.full(stats['cells'],48,I))]:
        data=numpy_to_vtk(arr,deep=True);data.SetName(key);grid.GetCellData().AddArray(data)
    lookup=vtkStringArray();lookup.SetName('physical_name_by_id');lookup.SetNumberOfValues(56)
    lookup.SetValue(1,'hydrofoil_wall');lookup.SetValue(48,'fluid')
    for i in range(1,46):lookup.SetValue(i+1,f'air_inlet_{i:03}')
    for i,k in enumerate(('inlet','outlet','yMin','yMax','zMin','zMax'),50):lookup.SetValue(i,k)
    grid.GetFieldData().AddArray(lookup)
    off=vtk_to_numpy(grid.GetCells().GetOffsetsArray());con=vtk_to_numpy(grid.GetCells().GetConnectivityArray())
    (case/'pieces').mkdir(exist_ok=True)
    master,parts=view.partitions(grid,xyz[con[off[:-1]],1],case,'hydrofoil.pvtu')
    view.check_pieces(grid,parts)
    restored=view.read(vtkXMLPUnstructuredGridReader,master)
    assert restored.GetNumberOfCells()==stats['cells'] and np.array_equal(restored.GetBounds(),grid.GetBounds())
    stats.update(pvtu_pieces=len(parts),pvtu_connectivity_readback='passed')
    (case/'quality.json').write_text(json.dumps(stats,indent=2)+'\n')

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export-pvtu',action='store_true',help='export and verify the most recently built case')
    if parser.parse_args().export_pvtu:export_pvtu()
    else:build()
