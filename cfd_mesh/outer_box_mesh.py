"""Conformal body-fitted outer rings joined to a graded Cartesian far field on a cuboid."""
from collections import defaultdict
from pathlib import Path
import shutil
import json
import numpy as np
from scipy.spatial import cKDTree
import gmsh
from mesh_first_layer import HERE
from export_stack_visualization import read, values, vtkXMLUnstructuredGridReader
import meshio

OUT = HERE/"complete_25"
SKIN = HERE/"layer_stack_25"/"paraview"
LOW = np.array([-100., -200., -100.])
HIGH = np.array([300., 200., 100.])
CAV_LO = np.array([-18., -122., -28.])
CAV_HI = np.array([126., 122., 28.])
from mesh_layer_stack import ParallelFronts, jacobian, check_intersections
from mesh_first_layer import layer_faces
from export_openfoam import header

I = np.int32
K = np.array([5.,8.,.5])
MID = (CAV_LO+CAV_HI)/2
RAD = (CAV_HI-CAV_LO)/2
NSTEP = 9
NCOLLAR = 2


def load_stack():
    surface = meshio.read(HERE/'quad_surface/hydrofoil_surface.msh')
    n = len(surface.points)
    blocks = [surface.cells_dict[k].astype('i4') for k in ('triangle','quad')]
    labels = [surface.cell_data_dict['gmsh:physical'][k] for k in ('triangle','quad')]
    nc = sum(map(len,blocks))
    points = np.empty((26*n,3))
    seen = np.zeros(25*nc,bool)
    valid_points = np.zeros(26*n,bool)
    vtkbase = np.concatenate([np.column_stack((f,f+n)).ravel() for f in (blocks[0][:,[0,2,1]],blocks[1])])
    offsets = np.r_[0,np.cumsum(np.repeat([6,8],list(map(len,blocks))))]
    for file in sorted((SKIN/'pieces').glob('*.vtu')):
        p = read(vtkXMLUnstructuredGridReader,file)
        ids = values(p.GetPointData().GetGlobalIds())
        xyz = values(p.GetPoints().GetData())
        assert np.array_equal(points[ids[valid_points[ids]]],xyz[valid_points[ids]])
        points[ids] = xyz
        valid_points[ids] = True
        cells = values(p.GetCellData().GetGlobalIds())
        assert not seen[cells].any()
        seen[cells] = True
        con = values(p.GetCells().GetConnectivityArray())
        off = values(p.GetCells().GetOffsetsArray())
        for typ,width in ((12,8),(13,6)):
            idx = np.flatnonzero(values(p.GetCellTypes())==typ)
            layer, src = np.divmod(cells[idx],nc)
            assert np.array_equal(ids[con[off[idx,None]+np.arange(width)]],
                    vtkbase[offsets[src,None]+np.arange(width)]+layer[:,None]*n)
        assert np.array_equal(values(p.GetCellData().GetArray('source_patch_id')),np.concatenate(labels)[cells%nc])
    assert seen.all() and valid_points.all() and np.array_equal(points[:n],surface.points)
    assert np.all(points.min(0)>LOW) and np.all(points.max(0)<HIGH)
    return surface,points,blocks,labels


def coordinates():
    x = np.r_[[-100,-79,-62,-48,-36,-26], np.linspace(-18,126,25),
              [130,134.5,139.5,145,151.5,159,167.5,177.5,189,202,217,234,254,276,300]]
    posy = np.r_[np.arange(0,109,4.5),114.5,122,131,142,155.5,172,192,200]
    posy = np.r_[posy[:-2],185,200]
    y = np.r_[-posy[:0:-1],posy]
    posz = np.array([0,2,4.2,6.7,9.6,13,17.1,22.1,28,35.2,44,54.8,68,83,100])
    z = np.r_[-posz[:0:-1],posz]
    return x,y,z


def cartesian():
    axes = coordinates()
    p = np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,3)
    shape = tuple(map(len,axes))
    ix = np.arange(len(p),dtype='i4').reshape(shape)
    offsets = [(0,0,0),(1,0,0),(1,1,0),(0,1,0),(0,0,1),(1,0,1),(1,1,1),(0,1,1)]
    box = np.column_stack([ix[a:a+shape[0]-1,b:b+shape[1]-1,c:c+shape[2]-1].ravel() for a,b,c in offsets])
    centres = (p[box[:,0]]+p[box[:,6]])/2
    box = box[~np.all((centres>CAV_LO)&(centres<CAV_HI),axis=1)]
    faces = []
    sides = []
    for axis,(low,high) in enumerate([([0,4,7,3],[1,2,6,5]),([0,1,5,4],[3,7,6,2]),([0,3,2,1],[4,5,6,7])]):
        for sign,definition in enumerate((low,high)):
            f = box[:,definition]
            c = p[f].mean(1)
            mask = np.all((c>=CAV_LO)&(c<=CAV_HI),axis=1)&(c[:,axis]==(CAV_LO if sign else CAV_HI)[axis])
            faces.append(f[mask])
            sides.append(f[c[:,axis]==(HIGH if sign else LOW)[axis]])
    used = np.unique(box)
    remap = np.full(len(p),-1,dtype='i4')
    remap[used] = np.arange(len(used))
    return p[used],remap[box],remap[np.vstack(faces)], [remap[s] for s in sides]




def warp(x):
    return np.sinh(K*(x-MID)/RAD)/np.sinh(K)


def unwarp(q):
    return MID+RAD*np.arcsinh(q*np.sinh(K))/K


def edges_of(blocks):
    edges, cells = [], []
    nc = 0
    for f in blocks:
        edges.append(np.stack((f,np.roll(f,-1,axis=1)),axis=-1).reshape(-1,2))
        cells.append(np.repeat(np.arange(nc,nc+len(f),dtype=I),f.shape[1]))
        nc += len(f)
    e = np.vstack(edges)
    cells = np.concatenate(cells)
    key = np.sort(e,axis=1)
    o = np.lexsort((key[:,1],key[:,0]))
    a,b = o[::2],o[1::2]
    assert np.array_equal(e[a],e[b,::-1])
    return e[a],cells[a],cells[b]


def regular_rings(surface,stack,blocks):
    n = len(surface.points)
    tags = [surface.cell_data_dict['gmsh:geometrical'][k] for k in ('triangle','quad')]
    fronts = ParallelFronts(surface.points,blocks,tags,HERE.parent/'naca_0015_45_inlets.zip')
    base = stack[n:2*n]-fronts.displacement(.008)
    rings = []
    h = .04*(1.2**25-1)
    dh = .008*1.2**24
    for i in range(NCOLLAR):
        dh *= 1.18
        h += dh
        rings.append(base+fronts.displacement(h))
    q = warp(rings[-1])
    # Spread neighbouring small surface cells near the two tips of the blunt
    # trailing-edge panel. Use the same 2-D map along the span.
    theta=np.arctan2(q[:,2],q[:,0])
    te=np.unique(np.concatenate([f[tag==58].ravel() for f,tag in zip(blocks,tags)]))
    te=te[abs(surface.points[te,1])<95]
    shift=np.zeros(n)
    for edge in (theta[te].min(),theta[te].max()):
        distance=theta-edge
        shift+=4.*distance*np.exp(-abs(distance)/.055)
    edge_spread=shift.copy()
    shift-=.25*np.sin(2*theta)*np.maximum(np.cos(theta),0)**2*np.clip((rings[-1][:,0]-85)/15,0,1)
    direction=q.copy()
    radius=np.hypot(q[:,0],q[:,2])
    direction[:,0]=radius*np.cos(theta+shift)
    direction[:,2]=radius*np.sin(theta+shift)
    projected=direction/np.max(abs(direction),axis=1)[:,None]
    def redistribute(eq,amount):
        angle=np.arctan2(eq[:,2],eq[:,0])+amount*edge_spread
        radius=np.hypot(eq[:,0],eq[:,2])
        result=eq.copy()
        result[:,0]=radius*np.cos(angle)
        result[:,2]=radius*np.sin(angle)
        return unwarp(result)
    rings[-1]=redistribute(q,.35)
    steps = 1.18**np.arange(NSTEP)
    for t in np.cumsum(steps)/steps.sum():
        amount=.5*(1-np.exp(-t/.025))*np.exp(-t/.23)*(1-t)
        rings.append(redistribute((1-t)*q+t*projected,amount))
    prev = stack[-n:]
    mask = np.ones(sum(map(len,blocks)),bool)
    for i,top in enumerate(rings):
        xyz = np.vstack((prev,top))
        jacobian(xyz,blocks)
        _,tri,_ = layer_faces(xyz,blocks,fronts.junctions,rib_columns=mask)
        if (hits:=check_intersections(xyz,tri)):
            raise ValueError(f'{hits} crossings at outer row {i+1}')
        prev=top
    return rings[:-1],direction,projected


def brick_faces(bricks):
    defs = ((0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7))
    f = np.vstack([bricks[:,row] for row in defs])
    own = np.tile(np.arange(len(bricks),dtype=I),6)
    key = np.ascontiguousarray(np.sort(f,axis=1)).view('V16').ravel()
    o = np.argsort(key)
    eq = key[o[1:]]==key[o[:-1]]
    a = o[:-1][eq]; b = o[1:][eq]
    exterior = o[~(np.r_[eq,False]|np.r_[False,eq])]
    return np.vstack((f[a],f[exterior])),np.r_[own[a],own[exterior]],np.r_[own[b],np.full(len(exterior),-1,I)]


def clip(poly, distances):
    if all(d>=-2e-14 for d in distances): return poly
    if all(d<=2e-14 for d in distances): return []
    out = []
    for i,cur in enumerate(poly):
        prev=poly[i-1]
        a,b=distances[i-1],distances[i]
        if (a>2e-14 and b < -2e-14) or (a < -2e-14 and b>2e-14):
            out.append(prev+(a/(a-b))*(cur-prev))
        if b>=-2e-14: out.append(cur)
    return out


def subdivide_axis(axis,n):
    return np.r_[np.concatenate([np.linspace(a,b,n,endpoint=False) for a,b in zip(axis[:-1],axis[1:])]),axis[-1]]


def graded_cartesian():
    """Insert two 2-to-1 coarsening steps between the cuboid skin and the bulk."""
    from export_openfoam import FACE_DEFS
    bp,bulk,_,_=cartesian()
    bf,bo,bn=brick_faces(bulk)
    cavity,_=face_grid(bp,bf,bo,bn,coordinates())
    # All faces here are oriented out of the body-fitted region.
    coarse=bp[bf[list(cavity.values())][:,::-1]]
    p0,pu,pv=coarse[:,0],coarse[:,1]-coarse[:,0],coarse[:,3]-coarse[:,0]
    shells=[]
    rows=[]
    for div,d in ((4,0.),(4,np.array([1.,1.55,.82])),(2,3.),(1,6.)):
        u,v=np.meshgrid(np.linspace(0,1,div+1),np.linspace(0,1,div+1),indexing='ij')
        shell=p0[:,None,None]+pu[:,None,None]*u[None,:,:,None]+pv[:,None,None]*v[None,:,:,None]
        shell=MID+(shell-MID)*(1+d/RAD)
        shells.append(shell.reshape(-1,3))
        rows.append(np.arange(shell.size//3,dtype=I).reshape(shell.shape[:-1])+sum(map(len,shells[:-1])))
    # Expand the coarse cuboid while preserving all six far-field planes.
    expanded=bp.copy()
    for j in range(3):
        expanded[:,j]=np.interp(bp[:,j],[LOW[j],CAV_LO[j],CAV_HI[j],HIGH[j]],
                                 [LOW[j],CAV_LO[j]-6,CAV_HI[j]+6,HIGH[j]])
    bulk=bulk+sum(map(len,shells))
    shells.append(expanded)
    def tiles(row):
        return np.stack((row[:,:-1,:-1],row[:,1:,:-1],row[:,1:,1:],row[:,:-1,1:]),axis=-1).reshape(-1,4)
    hexes=np.vstack((bulk,np.column_stack((tiles(rows[0]),tiles(rows[1])))))
    tets=[];pyrs=[]
    for row,up in zip(rows[1:3],rows[2:]):
        d=up.shape[1]-1
        i,j=np.meshgrid(2*np.arange(d),2*np.arange(d),indexing='ij')
        tiles3=np.stack([row[:,i+a,j+b].reshape(-1) for a,b in
                         ((0,0),(1,0),(2,0),(2,1),(2,2),(1,2),(0,2),(0,1),(1,1))],axis=1)
        upper=tiles(up)
        xyz=np.vstack(shells)
        centres=(xyz[tiles3[:,[0,2,4,6]]].mean(1)+xyz[upper].mean(1))/2
        apex=len(xyz)+np.arange(len(centres),dtype=I)
        shells.append(centres)
        for corners in ((0,1,8,7),(1,2,3,8),(8,3,4,5),(7,8,5,6)):
            pyrs.append(np.column_stack((tiles3[:,corners],apex)))
        pyrs.append(np.column_stack((upper[:,::-1],apex)))
        for side in range(4):
            a,m,b=tiles3[:,2*side],tiles3[:,2*side+1],tiles3[:,(2*side+2)%8]
            A,B=upper[:,side],upper[:,(side+1)%4]
            # Split the five-sided face into one quad and one triangle. Pick
            # the same diagonal across macro cells by ordering the physical ends.
            pa,pb=np.round(xyz[a],9),np.round(xyz[b],9)
            lower=(pa[:,0]<pb[:,0])|((pa[:,0]==pb[:,0])&((pa[:,1]<pb[:,1])|
                  ((pa[:,1]==pb[:,1])&(pa[:,2]<pb[:,2]))))
            for mask,tri,quad in ((lower,(m,A,a),(m,b,B,A)),(~lower,(m,b,B),(m,B,A,a))):
                tets.append(np.column_stack((*tri[::-1],apex))[mask])
                pyrs.append(np.column_stack((*quad[::-1],apex))[mask])
    allp=np.vstack(shells)
    _,first,remap=np.unique(np.round(allp,9),axis=0,return_index=True,return_inverse=True)
    pts=allp[first]
    cells={'hexahedron':remap[hexes].astype(I),'pyramid':remap[np.vstack(pyrs)].astype(I),
           'tetra':remap[np.vstack(tets)].astype(I)}
    raw=defaultdict(list);owners=defaultdict(list);base=0
    for kind,block in cells.items():
        owner=base+np.arange(len(block),dtype=I)
        for row in FACE_DEFS[kind]:
            raw[len(row)].append(block[:,row])
            owners[len(row)].append(owner)
        base+=len(block)
    records=[]
    for width in (3,4):
        f=np.vstack(raw[width]);o=np.concatenate(owners[width])
        key=np.ascontiguousarray(np.sort(f,axis=1)).view(f'V{4*width}').ravel()
        order=np.argsort(key);same=key[order[:-1]]==key[order[1:]]
        assert not np.any(same[1:]&same[:-1])
        a=order[:-1][same];b=order[1:][same]
        ext=order[~(np.r_[same,False]|np.r_[False,same])]
        if width==3: assert not len(ext)
        records.append((np.vstack((f[a],f[ext])),np.r_[o[a],o[ext]],np.r_[o[b],np.full(len(ext),-1,I)]))
    return pts,cells,records[0],records[1],[subdivide_axis(axis,4) for axis in coordinates()]


def face_grid(bp,bf,bo,bn,axes):
    cavity = {}
    outer = np.zeros(len(bf),I)
    for k in np.flatnonzero(bn<0):
        c = bp[bf[k]].mean(0)
        for axis in range(3):
            if c[axis]==LOW[axis] or c[axis]==HIGH[axis]:
                outer[k] = 50+2*axis+int(c[axis]==HIGH[axis])
                break
        else:
            axis, = np.flatnonzero((c==CAV_LO)|(c==CAV_HI))
            u,v = [d for d in range(3) if d!=axis]
            key = (axis,int(c[axis]==CAV_HI[axis]),
                   np.searchsorted(axes[u],c[u])-1,np.searchsorted(axes[v],c[v])-1)
            cavity[key] = k
    return cavity,outer


def overlay(blocks,q,projected,bp,bf,bo,bn,axes):
    grids=[np.sinh(K[j]*(axis-MID[j])/RAD[j])/np.sinh(K[j]) for j,axis in enumerate(axes)]
    cavity,outer = face_grid(bp,bf,bo,bn,axes)
    points = []
    table = {}
    def insert(qpt):
        key = tuple(np.round(qpt,11))
        if key not in table:
            table[key]=len(points)
            points.append(qpt.copy())
        return table[key]
    original=np.array([insert(p) for p in projected],I)
    cart=np.full(len(bp),-1,I)
    shell_nodes=np.unique(bf[list(cavity.values())])
    for i in shell_nodes: cart[i]=insert(warp(bp[i]))
    polys=[]; owner=[]; other=[]
    it=0
    sideidx = np.argmax(abs(projected),axis=1)
    signs = np.sign(projected[np.arange(len(q)),sideidx])
    for f in (face for block in blocks for face in block):
        directions=set((int(sideidx[i]),int(signs[i])) for i in f)
        # A small quad around a cube corner can cover the third adjacent plane
        # even when its own vertices fall on only two planes.
        if len(directions)>1: directions=[(a,s) for a in range(3) for s in (-1,1)]
        for axis,sign in directions:
            u,v=[d for d in range(3) if d!=axis]
            p=list(q[f])
            for d in (u,v):
                for s in (-1,1):
                    p=clip(p,[sign*x[axis]-s*x[d] for x in p])
                    if len(p)<3: break
                if len(p)<3: break
            if len(p)<3: continue
            proj=[x[[u,v]]/(sign*x[axis]) for x in p]
            low,high=np.min(proj,axis=0),np.max(proj,axis=0)
            i0,j0=[np.searchsorted(grids[d],low[j]+1e-13,side='right')-1 for j,d in enumerate((u,v))]
            i1,j1=[np.searchsorted(grids[d],high[j]-1e-13,side='left')-1 for j,d in enumerate((u,v))]
            for i in range(i0,i1+1):
                strip=clip(proj,[x[0]-grids[u][i] for x in proj])
                strip=clip(strip,[grids[u][i+1]-x[0] for x in strip])
                if len(strip)<3: continue
                for j in range(j0,j1+1):
                    tile=clip(strip,[x[1]-grids[v][j] for x in strip])
                    tile=clip(tile,[grids[v][j+1]-x[1] for x in tile])
                    if len(tile)<3: continue
                    ids=[]
                    for x in tile:
                        y=np.empty(3);y[axis]=sign;y[u]=x[0];y[v]=x[1]
                        ids.append(insert(y))
                    ids=[i for i,k in zip(ids,ids[-1:]+ids[:-1]) if i!=k]
                    if len(set(ids))<3: continue
                    assert len(ids)==len(set(ids))
                    polys.append(ids);owner.append(it);other.append(cavity[(axis,int(sign==1),i,j)])
        it+=1
    pp=unwarp(np.array(points))
    # Merge rare pairs separated only by independent floating point clipping.
    links=cKDTree(pp).query_pairs(2e-7,output_type='ndarray')
    remap=np.arange(len(pp),dtype=I)
    for x,y in links: remap[max(remap[x],remap[y])]=min(remap[x],remap[y])
    while not np.array_equal(remap,remap[remap]):remap=remap[remap]
    _,keep,remap=np.unique(remap,return_index=True,return_inverse=True)
    pp=pp[keep]
    original=remap[original]
    cart[shell_nodes]=remap[cart[shell_nodes]]
    pp[cart[shell_nodes]]=bp[shell_nodes]
    result=[]; cols=[]; bricks=[]
    for f,o,k in zip(polys,owner,other):
        ids=remap[f];ids=ids[ids!=np.roll(ids,1)]
        if len(ids)<3: continue
        assert len(ids)==len(set(ids))
        result.append(ids.astype(I));cols.append(o);bricks.append(k)
    print('Cuboid intersection polygons',len(result),'points',len(pp),flush=True)
    return pp,original,cart,result,np.array(cols,I),np.array(bricks,I),outer


def seam_paths(polys,cols,bricks):
    e=np.vstack([np.column_stack((f,np.roll(f,-1))) for f in polys])
    owner=np.repeat(np.arange(len(polys)),[len(f) for f in polys])
    key=np.sort(e,axis=1)
    order=np.lexsort((key[:,1],key[:,0]))
    if len(order)%2 or not np.array_equal(e[order[::2]],e[order[1::2],::-1]):
        _,counts=np.unique(key,axis=0,return_counts=True)
        raise ValueError(f'Open cuboid overlay: {sum(counts!=2)} nonpaired edges')
    i,j=order[::2],order[1::2]
    result=[]
    for groups in (cols,bricks):
        a,b=groups[owner[i]],groups[owner[j]]
        mask=a!=b
        groups_of_edges=defaultdict(list)
        for x,y,p in zip(a[mask],b[mask],e[i[mask]]):
            groups_of_edges[tuple(sorted((x,y)))].append(tuple(p))
        result.append(groups_of_edges)
    return result


def path(edges,a,b):
    if len(edges)==1:
        assert {a,b}==set(edges[0]); return [a,b]
    graph=defaultdict(list)
    for x,y in edges:
        graph[x].append(y);graph[y].append(x)
    pts=[a]
    assert len(graph[a])==len(graph[b])==1
    while pts[-1]!=b:
        opt=[k for k in graph[pts[-1]] if len(pts)==1 or k!=pts[-2]]
        assert len(opt)==1
        pts.append(opt[0])
        assert len(pts)<=len(edges)+1
    assert len(pts)==len(edges)+1
    return pts

class Faces:
    def __init__(self):
        self.blocks=[]
        self.loose=defaultdict(list)

    def add(self,f,o,n,patch=0):
        f=np.asarray(f,dtype=I)
        o=np.broadcast_to(np.asarray(o,dtype=I),(len(f),)).copy()
        n=np.broadcast_to(np.asarray(n,dtype=I),(len(f),)).copy()
        patch=np.broadcast_to(np.asarray(patch,dtype=I),(len(f),))
        flip=(n>=0)&(n<o)
        if flip.any():
            f=f.copy()
            f[flip]=f[flip,::-1]
            o[flip],n[flip]=n[flip].copy(),o[flip].copy()
        self.blocks.append((f,o,n,patch))
    def one(self,f,o,n,patch=0):
        self.loose[len(f)].append((f,o,n,patch))
    def pack(self):
        for items in self.loose.values():
            f,o,n,k=zip(*items)
            self.add(f,o,n,k)
        self.loose.clear()


def binary_list(file,arr):
    file.write(f'\n{len(arr)}\n('.encode())
    np.ascontiguousarray(arr).tofile(file)
    file.write(b')\n')


def write_foam(points,faces,names):
    poly=OUT/'constant'/'polyMesh'
    poly.mkdir(exist_ok=True,parents=True)
    faces.pack()
    width=np.concatenate([np.full(len(f),f.shape[1],dtype=I) for f,*_ in faces.blocks])
    own,nei,patch=[np.concatenate([k[i] for k in faces.blocks]) for i in (1,2,3)]
    ii=np.flatnonzero(nei>=0);bb=np.flatnonzero(nei<0)
    assert np.all(patch[ii]==0) and set(patch[bb])==set(names)
    order=np.r_[ii[np.lexsort((nei[ii],own[ii]))],bb[np.argsort(patch[bb],kind='stable')]]
    inv=np.empty(len(order),I);inv[order]=np.arange(len(order))
    starts=np.r_[0,np.cumsum(width[order],dtype=I)].astype(I)
    conn=np.empty(starts[-1],I);cursor=0
    for f,*_ in faces.blocks:
        for i in range(f.shape[1]):
            conn[starts[inv[cursor:cursor+len(f)]]+i]=f[:,i]
        cursor+=len(f)
    for name,kind,items in [('points','vectorField',[np.asarray(points/1000,dtype='<f8')]),
                            ('faces','faceCompactList',[starts,conn]),('owner','labelList',[own[order]]),
                            ('neighbour','labelList',[nei[order[:len(ii)]]])]:
        with (poly/name).open('wb') as out:
            out.write(header(kind,name).replace('format ascii;', 'format binary;\n    arch "LSB;label=32;scalar=64";').encode())
            for arr in items: binary_list(out,arr)
    start=len(ii)
    with (poly/'boundary').open('w',newline='\n') as out:
        out.write(header('polyBoundaryMesh','boundary')+f'{len(names)}\n(\n')
        for key,(label,typ) in sorted(names.items()):
            size=int((patch==key).sum())
            group = f' inGroups 2(symmetryPlane walls_{label[0]});\n' if typ=='symmetryPlane' else ''
            out.write(f'{label}\n{{\n type {typ};\n{group} nFaces {size};\n startFace {start};\n}}\n')
            start+=size
        out.write(')\n')
    assert start==len(order)
    (OUT/'system').mkdir(exist_ok=True)
    shutil.copyfile(HERE/'openfoam_case/system/controlDict',OUT/'system/controlDict')
    for name in ['fvSchemes','fvSolution']:
        shutil.copyfile(HERE.parent/'system'/name,OUT/'system'/name)
    (OUT/'hydrofoil.foam').touch()
    return len(order),len(ii)


def build():
    s,stack,blocks,labels=load_stack()
    gmsh.initialize()
    gmsh.option.setNumber('General.Terminal',0)
    try:
        rings,q,projected=regular_rings(s,stack,blocks)
    finally:
        gmsh.finalize()
    n=len(s.points);nc=sum(map(len,blocks))
    bp,cartcells,tri,(bf,bo,bn),axes=graded_cartesian()
    nb=sum(map(len,cartcells.values()))
    pp,vertex,cart,polys,cols,bricks,outer=overlay(blocks,q,projected,bp,bf,bo,bn,axes)
    fine,coarse=seam_paths(polys,cols,bricks)
    nlay=25+len(rings)+1
    basecell=(nlay-1)*nc
    bulkcell=nlay*nc
    offset=nlay*n
    assert offset==len(stack)+len(rings)*n
    unused=cart<0
    cp=np.where(unused,-1,cart+offset)
    cp[unused]=offset+len(pp)+np.arange(unused.sum(),dtype=I)
    xyz=np.vstack([stack,*rings,pp,bp[unused]])
    a,owners,neis=edges_of(blocks)
    faces=Faces()
    lower=0
    for f,lab in zip(blocks,labels):
        own=np.arange(lower,lower+len(f),dtype=I)
        faces.add(f[:,::-1],own,-1,lab)
        for k in range(nlay-1):
            faces.add(f+(k+1)*n,own+k*nc,own+(k+1)*nc)
        lower+=len(f)
    sides=np.column_stack((a[:,0],a[:,1],a[:,1]+n,a[:,0]+n))
    for k in range(nlay-1):
        faces.add(sides+k*n,owners+k*nc,neis+k*nc)
    for (u,v),x,y in zip(a,owners,neis):
        top=path(fine[tuple(sorted((x,y)))],vertex[v],vertex[u])
        faces.one([u+(nlay-1)*n,v+(nlay-1)*n,*[j+offset for j in top]],basecell+x,basecell+y)
    for p,col,brick in zip(polys,cols,bricks):
        faces.one(p+offset,basecell+col,bulkcell+bo[brick])
    cut={}
    for (x,y),edges in coarse.items():
        u,v=sorted(set(bf[x])&set(bf[y]))
        seq=path(edges,cart[u],cart[v])
        if len(seq)>2:cut[(u,v)]=[i+offset for i in seq[1:-1]]
    faces.add(cp[tri[0]],bulkcell+tri[1],bulkcell+tri[2])
    for f,o,nei,patch in zip(bf,bo,bn,outer):
        if nei<0 and not patch: continue
        poly=[]
        for u,v in zip(f,np.roll(f,-1)):
            poly.append(cp[u])
            extra=cut.get((min(u,v),max(u,v)))
            if extra: poly.extend(extra if u<v else extra[::-1])
        faces.one(poly,bulkcell+o,bulkcell+nei if nei>=0 else -1,patch)
    names={int(v[0]):(k,'wall' if k=='hydrofoil_wall' else 'patch') for k,v in s.field_data.items()}
    for i,k in enumerate(['inlet','outlet','yMin','yMax','zMin','zMax']):
        names[50+i]=(k,'patch' if i<2 else 'symmetryPlane')
    fcount,internal=write_foam(xyz,faces,names)
    stats=dict(units='m',cells=bulkcell+nb,points=len(xyz),faces=fcount,internal_faces=internal,
               existing_stack_cells=25*nc,outer_cells=(nlay-25)*nc+nb,
               outer_rows=nlay-25,cartesian_cells=len(cartcells["hexahedron"]),coarsening_pyramids=len(cartcells["pyramid"]),coarsening_tets=len(cartcells["tetra"]),interface_faces=nc,
               graded_box_interface_polygons=len(polys),source_faces_per_layer=nc,
               source_prisms_per_layer=len(blocks[0]),domain_bounds_mm=[LOW.tolist(),HIGH.tolist()],
               named_patches={k:v for k,v in names.values()})
    print(stats,flush=True)
    (OUT/'quality.json').write_text(json.dumps(stats,indent=2)+'\n')


if __name__=='__main__': build()
