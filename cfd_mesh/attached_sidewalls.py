"""Wall-attached 8-degree NACA0015 case. Geometry and grading are in mm."""
import argparse
import json
import re
import numpy as np
import gmsh
from scipy.spatial import cKDTree
import correct_quality as q
from rotate_quality_25 import rotated, taper, ANGLE

CASE = q.HERE / 'aoa8_attached_r15_ports05_x417_h06_cavitation_x20'
REFERENCE = q.HERE / 'quality_25_aoa8'
IDS = q.CACHE / f'{CASE.name}_ids.npz'
UPPER_SIZE_MM = 0.8
CAVITATION_HEIGHT_MM = 20.0
CAVITATION_EXTENSION_MM = 20.0
# End the fine wall band at the parameter-space rim of the outermost port.
END_DIST = np.array([.12, .29, .52, .79, q.PITCH/4])
STATIONS = np.sort(np.r_[np.linspace(-100, 100, 91), -100+END_DIST, 100-END_DIST])


class OpenSurface:
    """Nested lateral quadrilateral meshes, open at both wall junctions."""
    def __init__(self, profile):
        self.profile = profile
        m = profile.m
        u, y = np.meshgrid(np.arange(m, dtype=float), STATIONS)
        u, y = u.ravel(), y.ravel()
        i = np.arange((len(STATIONS)-1)*m, dtype=q.I)
        j = i//m*m + (i+1)%m
        faces = np.column_stack((i, j, j+m, i+m))
        self.levels = []
        for direction in ('span','chord','span','chord',None):
            level = dict(u=u, y=y, faces=[np.empty((0,3), q.I), faces])
            self.levels.append(level)
            if direction is None:
                break
            which = [1,3] if direction == 'span' else [0,2]
            edges = np.stack([faces[:,[a,(a+1)%4]] for a in which], axis=1)
            edges, inv = np.unique(np.sort(edges.reshape(-1,2), axis=1), axis=0, return_inverse=True)
            mids = np.full(faces.shape, -1, q.I)
            mids[:,which] = len(u) + inv.reshape(-1,2)
            level.update(edge=edges, mid=[np.empty((0,3), q.I), mids])
            a,b = edges.T
            u = np.r_[u, (u[a]+((u[b]-u[a]+m/2)%m-m/2)/2)%m]
            y = np.r_[y, (y[a]+y[b])/2]
            v0,v1,v2,v3 = faces.T
            lo,hi = mids[:,which].T
            if direction == 'span':
                first,second = (v0,v1,lo,hi),(hi,lo,v2,v3)
            else:
                first,second = (v0,lo,hi,v3),(lo,v1,v2,hi)
            faces = np.stack((np.column_stack(first),np.column_stack(second)), axis=1).reshape(-1,4)

    def ring(self, level, height):
        lev = self.levels[level]
        return self.profile.side(lev['u'], lev['y'], height, expand_tips=False)


def fill_outer(mesh, surface, points, front):
    m = surface.profile.m
    ring = points[:m][:,[0,2]]
    # Follow the upper edge of the layer stack before rotating the whole
    # near field. The first trailing-edge vertex closes the upper profile.
    upper = ring[:np.count_nonzero(surface.profile.panel < 3) + 1]
    # Express the downstream +x extension in the unrotated foil coordinates.
    downstream = CAVITATION_EXTENSION_MM * np.array([np.cos(ANGLE), np.sin(ANGLE)])
    upper = np.vstack((upper, upper[-1] + downstream))
    band = CAVITATION_HEIGHT_MM - q.HEIGHTS[-1]

    def cavitation_size(x, z):
        base = np.interp(x, upper[:,0], upper[:,1])
        dx = max(upper[0,0] - x, 0., x - upper[-1,0])
        dz = max(base - z, 0., z - base - band)
        return UPPER_SIZE_MM + .28 * np.hypot(dx, dz)

    section, rim, triangles, quads = q.outer_section(ring, size_limit=cavitation_size)
    free = np.ones(len(section), bool)
    free[rim] = False
    xz = section[free]
    distance = cKDTree(ring).query(xz)[0]
    blend = 1 - np.exp(-distance/12)
    # Far-field tangential faces are larger. Grade the spanwise extrusion to
    # their size, keeping the graded foil-side rings exactly conformal.
    half = len(STATIONS)//2
    widths = np.minimum(.85*1.22**np.arange(half), 2.4)
    far_half = 100 * np.r_[0,np.cumsum(widths)] / widths.sum() - 100
    far = np.r_[far_half, -far_half[-2::-1]]
    previous = None
    for j, (near, bulk) in enumerate(zip(STATIONS, far, strict=True)):
        y = near + blend*(bulk-near)
        ids = np.empty(len(section), q.I)
        ids[rim] = front[j*m:(j+1)*m]
        ids[free] = mesh.vertices(np.column_stack((xz[:,0], y, xz[:,1])))
        if previous is not None:
            for faces, kind in ((triangles,'wedge'),(quads,'hexahedron')):
                if not len(faces):
                    continue
                r = faces[:,::-1]
                mesh.elements(kind,np.column_stack((previous[r], ids[r])))
        previous = ids


def write_fields():
    dest = CASE/'0'
    dest.mkdir(exist_ok=True)
    for path in (REFERENCE/'0').iterdir():
        text = path.read_text()
        wall = re.search(r'\bhydrofoil_wall\s*(\{[^{}]*\})', text)[1]
        for name in ('yMin','yMax'):
            text,n = re.subn(r'(\b'+name+r'\s*)\{\s*type\s+symmetryPlane;\s*\}',lambda m:m[1]+wall,text)
            assert n == 1
        (dest/path.name).write_text(text,newline='\n')


def build():
    gmsh.initialize()
    gmsh.option.setNumber('General.Terminal', 0)
    try:
        profile = q.Profile(upper_size_mm=UPPER_SIZE_MM)
        surf = OpenSurface(profile)
        mesh = q.Mesh()
        top, front, wall, labels = q.layer_stack(mesh,surf)
        near_cells = mesh.ncell
        fill_outer(mesh,surf,top,front)
        for i, p in enumerate(mesh.points):
            x, _, z = p.T
            weight = taper(-12-x,88)*taper(x-115,185)*taper(abs(z)-18,82)
            mesh.points[i] = rotated(p/1000,ANGLE*weight)*1000
        q.CACHE.mkdir(exist_ok=True)
        mesh.finish(wall,labels,case=CASE,id_file=IDS,attached=True)
        write_fields()
        stats = dict(cells=mesh.ncell,foil_layer_cells=near_cells,foil_layer_heights_mm=np.diff(q.HEIGHTS).tolist(),
                     upper_target_size_mm=UPPER_SIZE_MM,cavitation_height_mm=CAVITATION_HEIGHT_MM,
                     cavitation_extension_x_mm=CAVITATION_EXTENSION_MM,
                     rib_axis_xz_mm=profile.center.tolist(),rib_radius_mm=float(profile.radius),
                     port_radius_mm=profile.port_radius,port_count=len(profile.ports),
                     port_center_height_mm=profile.ports[0]['center_z_mm']-profile.center[1],
                     port_projection_angle_deg=float(np.rad2deg(profile.port_angle)),
                     domain_bounds_mm=[[-100,-100,-100],[300,100,100]],aoa_deg=8,
                     spanwise_stations_at_outer_foil_ring_mm=STATIONS.tolist())
        (CASE/'quality.json').write_text(json.dumps(stats,indent=2)+'\n')
        print('Built',mesh.ncell,'cells.',flush=True)
    finally:
        gmsh.finalize()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export-pvtu',action='store_true')
    if parser.parse_args().export_pvtu:
        q.export_pvtu(CASE,IDS)
    else:
        build()
