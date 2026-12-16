"""Mesh the wall-attached 8-degree NACA0015 with a solid rib. Lengths are in mm."""
import argparse
import json
import re
import sys
from pathlib import Path
import numpy as np
import gmsh
from scipy.spatial import cKDTree
import correct_quality as q
from rotate_quality_25 import rotated, taper, ANGLE

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

CASE = q.HERE / 'aoa8_wall_only_rib_r15_x417_cavitation_x20'
IDS = q.CACHE / f'{CASE.name}_ids.npz'
UPPER_SIZE_MM = 0.8
CAVITATION_HEIGHT_MM = 20.0
CAVITATION_EXTENSION_MM = 20.0
# Refine the spanwise rows where the first foil layer meets a sidewall.
SIDEWALL_DISTANCES = np.array([.12, .29, .52, .79, 1.11])
STATIONS = np.sort(np.r_[np.linspace(-100, 100, 91), -100+SIDEWALL_DISTANCES, 100-SIDEWALL_DISTANCES])
# Widen layers 15 and 16 by 6 microns each at the last spanwise transition
# to keep trailing-edge non-orthogonality below 70 degrees. Taper the offsets
# to preserve the first layer, monotone growth and total stack thickness.
HEIGHTS = q.HEIGHTS + np.interp(np.arange(len(q.HEIGHTS)),
                                [0, 10, 14, 16, 17, 18, 20, 25],
                                [0, 0, -.006, .006, .0095, .011, .011, 0])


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
    # Follow the top of the wall layers through the first trailing-edge
    # vertex. Extend along world +x, expressed in the unrotated foil frame.
    upper = ring[:np.count_nonzero(surface.profile.panel < 3) + 1]
    downstream = CAVITATION_EXTENSION_MM * np.array([np.cos(ANGLE), np.sin(ANGLE)])
    upper = np.vstack((upper, upper[-1] + downstream))
    band = CAVITATION_HEIGHT_MM - HEIGHTS[-1]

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
    patch_names = dict(water_inlet='inlet', water_outlet='outlet', farfield_bottom='zMin',
                       farfield_top='zMax', farfield_span_min='yMin', farfield_span_max='yMax')
    for path in (q.HERE.parent/'0').iterdir():
        if path.name.startswith('.') or not path.is_file():
            continue
        text = path.read_text()
        text = re.sub(r'(?m)^\s*air_inlet_\d+\s*\{[^{}]*\}\n', '', text)
        wall = re.search(r'(?m)^    hydrofoil_wall(\s*\{[^{}]*\})', text)[1]

        def update_patch(match):
            name, block = match.groups()
            patch = patch_names[name]
            if patch in ('yMin', 'yMax'):
                block = wall
            elif patch in ('zMin', 'zMax'):
                block = re.sub(r'(\btype\s+)symmetry;', r'\1symmetryPlane;', block)
            return f'    {patch}{block}'

        text, count = re.subn(r'(?m)^    ('+'|'.join(patch_names)+r')(\s*\{[^{}]*\})', update_patch, text)
        assert count == len(patch_names), path
        (dest/path.name).write_text(text,newline='\n')


def build():
    gmsh.initialize()
    gmsh.option.setNumber('General.Terminal', 0)
    try:
        profile = q.Profile(injectors=False, upper_size_mm=UPPER_SIZE_MM)
        surf = OpenSurface(profile)
        mesh = q.Mesh()
        top, front, wall, labels = q.layer_stack(mesh,surf,HEIGHTS)
        near_cells = mesh.ncell
        fill_outer(mesh,surf,top,front)
        for i, p in enumerate(mesh.points):
            x, _, z = p.T
            weight = taper(-12-x,88)*taper(x-115,185)*taper(abs(z)-18,82)
            mesh.points[i] = rotated(p/1000,ANGLE*weight)*1000
        q.CACHE.mkdir(exist_ok=True)
        mesh.finish(wall,labels,case=CASE,id_file=IDS,attached=True)
        write_fields()
        stats = dict(cells=mesh.ncell,foil_layer_cells=near_cells,foil_layer_heights_mm=np.diff(HEIGHTS).tolist(),
                     upper_target_size_mm=UPPER_SIZE_MM,cavitation_height_mm=CAVITATION_HEIGHT_MM,
                     cavitation_extension_x_mm=CAVITATION_EXTENSION_MM,
                     domain_bounds_mm=[[-100,-100,-100],[300,100,100]],aoa_deg=8,
                     rib_radius_mm=round(float(profile.radius),10),rib_x_mm=float(profile.center[0]),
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
