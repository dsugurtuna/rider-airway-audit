"""Physical RAS world-coordinate loading, common-box clipping, and 3D branching tree extraction."""
from __future__ import annotations

import numpy as np
import nibabel as nib
from nibabel.orientations import io_orientation
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


def load_ras_zyx(path):
    """Load NIfTI reoriented to canonical RAS, returning (arr_zyx, sp_zyx, affine_ras_xyz)."""
    img = nib.load(str(path))
    ro = img.as_reoriented(io_orientation(img.affine))
    arr_zyx = np.asarray(ro.dataobj).transpose(2, 1, 0)
    sp_zyx = np.array(ro.header.get_zooms()[:3][::-1], dtype=float)
    affine_ras = np.asarray(ro.affine, dtype=float)
    return arr_zyx, sp_zyx, affine_ras


def save_ras_zyx(arr_zyx, affine_ras, out_path, dtype=np.uint8):
    """Save a canonical-RAS (z, y, x) array back to NIfTI with exact affine_ras."""
    data_xyz = np.asarray(arr_zyx, dtype=dtype).transpose(2, 1, 0)
    img = nib.Nifti1Image(data_xyz, affine_ras)
    img.set_qform(affine_ras, code=1)
    img.set_sform(affine_ras, code=1)
    nib.save(img, str(out_path))


def physical_box_from_shape(shape_zyx, affine_ras):
    """Return axis-aligned (min_xyz, max_xyz) of voxel centers in canonical RAS mm."""
    nz, ny, nx = shape_zyx
    corners_xyz = np.array([
        [0, 0, 0, 1],
        [nx - 1, 0, 0, 1],
        [0, ny - 1, 0, 1],
        [0, 0, nz - 1, 1],
        [nx - 1, ny - 1, nz - 1, 1],
    ], dtype=float)
    world = (affine_ras @ corners_xyz.T).T[:, :3]
    return world.min(axis=0), world.max(axis=0)


def common_physical_box(items):
    """Compute intersection of physical RAS boxes across [(shape_zyx, affine_ras), ...]."""
    mins, maxs = [], []
    for shape_zyx, affine_ras in items:
        mn, mx = physical_box_from_shape(shape_zyx, affine_ras)
        mins.append(mn)
        maxs.append(mx)
    box_min = np.max(np.vstack(mins), axis=0)
    box_max = np.min(np.vstack(maxs), axis=0)
    if not np.all(box_max > box_min):
        raise ValueError(f"Empty physical intersection box: min={box_min}, max={box_max}")
    return box_min, box_max


def clip_mask_to_box(mask_zyx, affine_ras, box_min, box_max):
    """Zero out voxels outside the physical RAS [box_min, box_max] box."""
    nz, ny, nx = mask_zyx.shape
    inv = np.linalg.inv(affine_ras)
    # Compute voxel-index bounds in canonical RAS (x, y, z) using box corners
    corners = np.array([
        [x, y, z, 1.0]
        for x in (box_min[0], box_max[0])
        for y in (box_min[1], box_max[1])
        for z in (box_min[2], box_max[2])
    ])
    ijk = (inv @ corners.T).T[:, :3]
    lo_xyz = np.maximum(np.ceil(ijk.min(axis=0) - 1e-4).astype(int), 0)
    hi_xyz = np.minimum(np.floor(ijk.max(axis=0) + 1e-4).astype(int) + 1, [nx, ny, nz])
    out = np.zeros_like(mask_zyx, dtype=mask_zyx.dtype)
    out[lo_xyz[2]:hi_xyz[2], lo_xyz[1]:hi_xyz[1], lo_xyz[0]:hi_xyz[0]] = \
        mask_zyx[lo_xyz[2]:hi_xyz[2], lo_xyz[1]:hi_xyz[1], lo_xyz[0]:hi_xyz[0]]
    return out


def resample_to_spacing(arr, sp_in, sp_out, order=1, out_shape=None):
    sp_in = np.asarray(sp_in, float)
    sp_out = np.asarray(sp_out, float)
    a = arr.astype(np.float32, copy=False)
    if out_shape is None:
        out_shape = tuple(int(np.floor((n - 1) * si / so)) + 1 for n, si, so in zip(arr.shape, sp_in, sp_out))
    matrix = sp_out / sp_in
    return ndi.affine_transform(a, matrix, offset=0.0, output_shape=out_shape, order=order,
                                mode="nearest", prefilter=(order > 1))


def largest_component(mask):
    lab, n = ndi.label(mask, structure=np.ones((3, 3, 3)))
    if n <= 1:
        return mask
    sizes = ndi.sum(mask, lab, index=np.arange(1, n + 1))
    return lab == (int(np.argmax(sizes)) + 1)


def analyse_airway_tree_world(mask_zyx, sp_zyx, affine_ras, iso=0.5, margin_mm=5.0,
                              spur_factor=1.5, min_spur_mm=1.0):
    """Extract airway branches and centerlines in patient world RAS mm coordinates."""
    from skimage.morphology import skeletonize
    from skan import Skeleton, summarize
    import networkx as nx

    mask = mask_zyx > 0
    idx = np.argwhere(mask)
    if len(idx) == 0:
        return [], {"n_skel_px": 0, "mask_ml": 0.0, "root_z_ras": float("nan"), "carina_ras": None}

    lo = np.maximum(idx.min(0) - np.ceil(margin_mm / sp_zyx).astype(int), 0)
    hi = np.minimum(idx.max(0) + np.ceil(margin_mm / sp_zyx).astype(int) + 1, mask.shape)
    crop = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    m_iso = resample_to_spacing(crop.astype(np.float32), sp_zyx, (iso, iso, iso), order=1) > 0.5
    m_iso = largest_component(m_iso)
    edt = ndi.distance_transform_edt(m_iso, sampling=iso).astype(np.float32)
    skel = skeletonize(m_iso)

    sk = Skeleton(skel, spacing=iso)
    for _ in range(3):
        df = summarize(sk, separator="_")
        drop = []
        for i, row in df.iterrows():
            if int(row["branch_type"]) != 1:
                continue
            src = np.array([row[f"image_coord_src_{k}"] for k in range(3)])
            dst = np.array([row[f"image_coord_dst_{k}"] for k in range(3)])
            e_src = edt[tuple(np.clip(np.round(src).astype(int), 0, np.array(edt.shape) - 1))]
            e_dst = edt[tuple(np.clip(np.round(dst).astype(int), 0, np.array(edt.shape) - 1))]
            r_j = max(e_src, e_dst)
            if row["branch_distance"] < max(spur_factor * r_j, min_spur_mm):
                drop.append(i)
        if not drop:
            break
        sk = sk.prune_paths(drop)

    df = summarize(sk, separator="_")
    scale_zyx = iso / sp_zyx

    def iso_to_ras(coords_zyx):
        # coords_zyx is (N, 3) in iso voxel units within crop
        vox_zyx = lo[None, :] + coords_zyx * scale_zyx[None, :]
        vox_xyz1 = np.column_stack([vox_zyx[:, 2], vox_zyx[:, 1], vox_zyx[:, 0], np.ones(len(vox_zyx))])
        return (affine_ras @ vox_xyz1.T).T[:, :3].astype(np.float32)

    branches = []
    G = nx.MultiGraph()
    for i, row in df.iterrows():
        coords = sk.path_coordinates(i)
        n = len(coords)
        e = edt[tuple(np.clip(np.round(coords).astype(int), 0, np.array(edt.shape) - 1).T)]
        a, b = int(np.floor(0.2 * n)), int(np.ceil(0.8 * n))
        core = e[a:b] if b - a >= 1 else e
        diam = max(2.0 * float(np.median(core)) - iso, iso)
        pts_ras = iso_to_ras(coords)
        # True Euclidean arc length along RAS world centerline
        if len(pts_ras) >= 2:
            len_mm = float(np.sum(np.linalg.norm(np.diff(pts_ras, axis=0), axis=1)))
        else:
            len_mm = float(row["branch_distance"])
        br = {
            "bid": int(i),
            "src": int(row["node_id_src"]),
            "dst": int(row["node_id_dst"]),
            "type": int(row["branch_type"]),
            "length_mm": len_mm,
            "diam_mm": diam,
            "pts_ras": pts_ras,
        }
        branches.append(br)
        G.add_edge(br["src"], br["dst"], key=br["bid"])

    deg = dict(G.degree())
    comp = max(nx.connected_components(G), key=len)
    endpoints = [
        b for b in branches
        if (deg.get(b["src"], 0) == 1 or deg.get(b["dst"], 0) == 1) and b["src"] in comp
    ]

    def top_z_ras(b):
        return float(b["pts_ras"][:, 2].max())

    if endpoints:
        root_br = max(endpoints, key=top_z_ras)
        root_node = root_br["src"] if deg[root_br["src"]] == 1 else root_br["dst"]
    else:
        root_br = max(branches, key=top_z_ras)
        root_node = root_br["src"]

    node_depth = {root_node: 0}
    gen = {}
    frontier = [root_node]
    by_node = {}
    for b in branches:
        by_node.setdefault(b["src"], []).append(b)
        by_node.setdefault(b["dst"], []).append(b)
    while frontier:
        nxt = []
        for nd in frontier:
            for b in by_node.get(nd, []):
                if b["bid"] in gen:
                    continue
                gen[b["bid"]] = node_depth[nd]
                other = b["dst"] if b["src"] == nd else b["src"]
                if other not in node_depth:
                    node_depth[other] = node_depth[nd] + 1
                    nxt.append(other)
        frontier = nxt

    for b in branches:
        b["gen"] = gen.get(b["bid"], -1)

    # Carina = distal endpoint of gen 0 trachea branch
    gen0 = [b for b in branches if b["gen"] == 0]
    carina_ras = None
    if gen0:
        b0 = max(gen0, key=lambda b: b["length_mm"])
        idx_minz = int(np.argmin(b0["pts_ras"][:, 2]))
        carina_ras = b0["pts_ras"][idx_minz].tolist()

    # Use native mask volume (in mL) AND iso volume
    vox_ml = float(np.prod(sp_zyx)) / 1000.0
    meta = {
        "n_skel_px": int(skel.sum()),
        "mask_ml_native": float(mask.sum()) * vox_ml,
        "mask_ml_iso": float(m_iso.sum()) * (iso ** 3) / 1000.0,
        "root_z_ras": top_z_ras(root_br),
        "carina_ras": carina_ras,
    }
    return branches, meta


def extract_peripheral_vessel_bifurcations(vessel_mask_zyx, lung_mask_zyx, sp_zyx, affine_ras,
                                           shell_mm=20.0, iso=0.75, min_cluster_mm=1.5):
    """Extract skeleton points and merged degree>=3 bifurcation coordinates (RAS mm) in peripheral lung shell."""
    from skimage.morphology import skeletonize
    from skan import Skeleton, summarize
    import networkx as nx

    lung = lung_mask_zyx > 0
    if not np.any(lung):
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

    # Distance inward from lung boundary (pleural surface) in mm
    idx = np.argwhere(lung)
    margin = np.ceil(5.0 / sp_zyx).astype(int)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + margin + 1, lung.shape)
    lung_crop = lung[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    vess_crop = (vessel_mask_zyx > 0)[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]

    lung_iso = resample_to_spacing(lung_crop.astype(np.float32), sp_zyx, (iso, iso, iso), order=1) > 0.5
    vess_iso = resample_to_spacing(vess_crop.astype(np.float32), sp_zyx, (iso, iso, iso), order=1) > 0.5
    # Distance from outside lung
    dist_from_pleura = ndi.distance_transform_edt(lung_iso, sampling=iso)
    shell_iso = lung_iso & (dist_from_pleura <= shell_mm)
    vess_shell = vess_iso & shell_iso
    if vess_shell.sum() < 20:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

    skel = skeletonize(vess_shell)
    skel_coords = np.argwhere(skel)
    scale_zyx = iso / sp_zyx

    def iso_to_ras(coords_zyx):
        if len(coords_zyx) == 0:
            return np.zeros((0, 3), dtype=np.float32)
        vox_zyx = lo[None, :] + coords_zyx * scale_zyx[None, :]
        vox_xyz1 = np.column_stack([vox_zyx[:, 2], vox_zyx[:, 1], vox_zyx[:, 0], np.ones(len(vox_zyx))])
        return (affine_ras @ vox_xyz1.T).T[:, :3].astype(np.float32)

    skel_ras = iso_to_ras(skel_coords)

    # Prune short spurs < 2.0 mm so degree>=3 junctions reflect true bifurcations, not skeletonization noise
    sk = Skeleton(skel, spacing=iso)
    for _ in range(2):
        df = summarize(sk, separator="_")
        drop = [int(i) for i, r in df.iterrows() if int(r["branch_type"]) == 1 and r["branch_distance"] < 2.0]
        if not drop:
            break
        sk = sk.prune_paths(drop)
    df = summarize(sk, separator="_")
    G = nx.MultiGraph()
    node_coords = {}
    for i, r in df.iterrows():
        s, d = int(r["node_id_src"]), int(r["node_id_dst"])
        G.add_edge(s, d, key=int(i))
        node_coords[s] = np.array([r[f"image_coord_src_{k}"] for k in range(3)], dtype=float)
        node_coords[d] = np.array([r[f"image_coord_dst_{k}"] for k in range(3)], dtype=float)

    junc_iso = np.array([node_coords[n] for n, deg in G.degree() if deg >= 3], dtype=float)
    if len(junc_iso) == 0:
        return skel_ras, np.zeros((0, 3), dtype=np.float32)
    junc_ras = iso_to_ras(junc_iso)

    # Merge nearby junction nodes within min_cluster_mm (e.g. 4-way cluster of two 3-way nodes)
    tree = cKDTree(junc_ras)
    groups = tree.query_ball_tree(tree, r=min_cluster_mm)
    visited = set()
    merged = []
    for idx_n in range(len(junc_ras)):
        if idx_n in visited:
            continue
        comp = set()
        stack = [idx_n]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            comp.add(cur)
            for nb in groups[cur]:
                if nb not in visited:
                    stack.append(nb)
        merged.append(junc_ras[list(comp)].mean(axis=0))
    return skel_ras, np.array(merged, dtype=np.float32)


def branch_hit_rate(branches_src, pts_target_ras, tol_mm=1.5):
    """For each branch in branches_src (length >= 3mm), compute fraction of points within tol_mm of pts_target_ras."""
    if len(pts_target_ras) == 0:
        return [0.0] * len(branches_src)
    tree = cKDTree(pts_target_ras)
    fracs = []
    for b in branches_src:
        d, _ = tree.query(b["pts_ras"], workers=1)
        fracs.append(float(np.mean(d <= tol_mm)))
    return fracs
