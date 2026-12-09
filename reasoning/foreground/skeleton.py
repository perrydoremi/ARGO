"""Skeletonization of one tree.

``build_tree`` takes the tree's cell of the fused cloud, trellis taken out, and traces the chains of the trunk and the
branches, tapered and smoothed. It writes the skeleton as a tree file that ``complete`` finishes, with a closed tube
mesh, the trunk radius measured in the cloud and the height up to which the trunk may still be extended.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2
import numpy as np

from argo import cameras, compare, evaluate, treefile

from refinement import coverage

from reconstruction import recon

log = logging.getLogger("argo.skeleton")

#: The tree's cell of the cloud (``tree_points``)
HALF_WIDTH_M = 1.2       #: across-row half width of the points assigned to trees
MIN_Z_M = 0.10           #: points below this height stay out: the ground and the mound around the foot
MAX_POINTS = 60000
#: The geodesic-level skeleton (``skeleton_graph``)
SKEL_VOXEL_M = 0.01
SKEL_LINK_M = 0.035      #: graph edges between points closer than this
SKEL_LEVEL_M = 0.03      #: geodesic bin width
SKEL_BRIDGE_M = 0.12     #: a level cluster with no graph link to the level below joins the nearest lower node within this
SKEL_RADIUS_MAX_M = 0.045
BRIDGE_MAX_M = 0.6
BRIDGE_MAX_BLIND_M = 0.5  #: below the horizon the photographs cannot tell wood from ground: short, collinear bridges only
BRIDGE_CANDIDATES = 5
BRIDGE_MAX_TURN_DEG = 70.0   #: between the bridge and the piece's own direction at its root
BRIDGE_COLLINEAR_DEG = 35.0  #: the stricter bound for a blind bridge
MIN_VIEWS = 2
BRIDGE_SUPPORT = 0.5     #: mean coverage along the projected bridge
PIECE_SUPPORT = 0.30     #: mean coverage at a free piece's projected points
BRIDGE_SAMPLES = 24
VIEW_RANGE_M = 1.8
MAX_VIEWS = 6
GRID_M = 0.005
RADIUS_GAIN = 0.9        #: radius = gain x the cluster spread across the branch
RADIUS_MIN_M = 0.006
MIN_PIECE_POINTS = 6
GAP_MAX_M = 0.15         #: second pass: a free piece whose root or tip lies this close to the tree is joined (stereo drop-outs)
#: The trunk continued through the free pieces ahead of its end (``continue_trunk``)
TRUNK_CONT_ZONE_M = 0.5       #: the trunk's nodes within this of its end are the anchors a piece can continue it from
TRUNK_CONT_GAP_M = 0.5        #: a piece's end this close to an anchor can continue the trunk ...
TRUNK_CONT_TURN_DEG = 35.0    #: ... if the bridge to it turns at most this much from the trunk's direction at the anchor ...
TRUNK_CONT_PIECE_DEG = 60.0   #: ... and the piece itself leads on within this of that direction
TRUNK_CONT_ROUNDS = 20        #: at most this many pieces are chained
#: How high the trunk may still be extended (``leader_limit``): never above the wood the cloud and the photographs show
TOP_REACH_M = 0.3             #: the cloud's top is read from the points this close to the trunk's line
TOP_PERCENTILE = 99.5
TOP_MIN_POINTS = 20
SMOOTH_PASSES = 4        #: Taubin passes along every chain (lambda 0.5, mu -0.53: no shrinkage)
RADIUS_SIGMA = 1.5       #: Gaussian sigma (in nodes) for the radius profile along a chain
CURVE_STEP_M = 0.01      #: the spline through a chain is sampled this densely for the surface
BLEND_MIN_M, BLEND_MAX_M = 0.004, 0.02  #: smooth-union fillet at a chain's junction = its root radius, clipped
FAR_M = 0.1              #: the signed distance grid starts at this (finite) value
MESH_SMOOTH_ITERS = 10   #: Taubin passes on the marching-cubes mesh (removes the grid staircase, keeps the volume)
CONT_LOOKAHEAD = 4       #: chain continuation: direction measured over this many nodes behind and ahead of a junction
CONT_SIZE_W = 0.3        #: weight of log subtree size (0-1) against the direction cosine when choosing the continuation
CONT_UP_W = 1.0          #: the trunk's extra preference for the vertical child
TRUNK_KNOT_M = 0.4       #: knot spacing of the least-squares spline fitted to the trunk chain
#: The trunk's radius (``trunk_radius``): the one radius that is measured. The completion sizes every branch from it.
TRUNK_BAND_M = (0.2, 0.6)        #: read between these heights: above the mound at the foot, below most branches (min, max)
TRUNK_SLAB_M = 0.05              #: ... in slabs this thick
TRUNK_REACH_M = 0.10             #: ... from the points this close to the trunk's axis
TRUNK_SLAB_POINTS = 15           #: a slab needs this many points, and the trunk ``TRUNK_SLABS`` such slabs
TRUNK_SLABS = 3
TRUNK_WIDTH_PERCENTILES = (5, 95)   #: a slab's width is this percentile range of its points along the row (min, max) ...
TRUNK_WIDTH_COVER = 0.9          #: ... which spans this share of the trunk's width
TRUNK_SLAB_PERCENTILE = 30       #: the trunk is as wide as its narrower slabs: junctions and neighbours only add width
ROOT_NODES = 10                  #: a piece's root takes the median radius of this many nodes up its main line (``taper``)


# ------------------------------------------------------------------ views
class ViewSupport:
    """Wood support of a 3D sample in one photograph: coverage above the horizon, row mask below."""

    def __init__(self, cam: dict, shift: np.ndarray):
        self.cam, self.shift = cam, shift
        photo = cv2.imread(str(recon.frames_dir(cam["capture"]) / cam["frame"]))
        sky = compare.sky_mask_photo(photo)
        self.hz = compare.horizon_row(sky)
        cov = coverage.load(cam)
        if cov is None:
            cov = (~sky).astype(np.float32)
        _, rowmask = evaluate.row_projection(cam)
        rm = cv2.dilate(rowmask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32) if rowmask is not None else np.zeros_like(cov)
        self.support = cov.copy()
        self.support[self.hz:] = rm[self.hz:]
        self.support = cv2.dilate(self.support, np.ones((3, 3), np.uint8))  # 1 px tolerance for the calibration
        self.H, self.W = self.support.shape

    def sample(self, P: np.ndarray, above_only: bool = False) -> np.ndarray:
        """Support in [0, 1] of each point (NaN when outside the frame, or below the horizon with ``above_only``)."""
        u, v, z = cameras.project(P + self.shift, self.cam)
        ok = (z > 0.3) & (u >= 0) & (u < self.W - 1) & (v >= 0) & (v < self.H - 1)
        if above_only:
            ok &= v < self.hz
        out = np.full(len(P), np.nan, np.float32)
        out[ok] = self.support[v[ok].astype(int), u[ok].astype(int)]
        return out


def views_for(tree_x: float, cams: list, shift: np.ndarray, cache: dict) -> list:
    near = [c for c in cams if c["kind"] == "frame" and abs(c["C"][0] - shift[0] - tree_x) < VIEW_RANGE_M]
    near.sort(key=lambda c: c["C"][0])
    if len(near) > MAX_VIEWS:
        near = [near[i] for i in np.linspace(0, len(near) - 1, MAX_VIEWS).round().astype(int)]
    out = []
    for c in near:
        if c["name"] not in cache:
            cache[c["name"]] = ViewSupport(c, shift)
        out.append(cache[c["name"]])
    return out


def supported(P: np.ndarray, views: list, threshold: float, above_only: bool = False) -> tuple[bool, int, float]:
    """Whether at least ``MIN_VIEWS`` views see the samples on wood. Returns (ok, n_views, mean support)."""
    n, means = 0, []
    for v in views:
        s = v.sample(P, above_only=above_only)
        if np.isfinite(s).sum() >= max(3, len(P) // 2):
            means.append(float(np.nanmean(s)))
            if means[-1] >= threshold:
                n += 1
    return n >= MIN_VIEWS, n, (float(np.mean(means)) if means else float("nan"))


def _direction(pos, parent, children, r, n=4):
    """Unit direction of a piece at its root: root towards its n-th descendant along the main line."""
    k, steps = r, 0
    while children[k] and steps < n:
        k = children[k][0]; steps += 1
    d = pos[k] - pos[r]
    L = np.linalg.norm(d)
    return d / L if L > 1e-6 else None


# ------------------------------------------------------------------ the cloud of one tree
def tree_points(P: np.ndarray, C: np.ndarray, trees: list, k: int, excl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The cloud of tree ``k``'s cell in its local frame (foot at the origin): row band, ``excl`` points removed."""
    xs = np.array([t["x_m"] for t in trees])
    j = next((i for i, t in enumerate(trees) if t.get("index", i) == k), None)  # list position of tree index k
    if j is None:
        raise KeyError(f"tree {k} is not in the list")
    t = trees[j]
    lo = 0.5 * (xs[j - 1] + xs[j]) if j > 0 else xs[j] - 0.8
    hi = 0.5 * (xs[j + 1] + xs[j]) if j + 1 < len(xs) else xs[j] + 0.8
    m = (P[:, 0] > lo) & (P[:, 0] < hi) & (np.abs(P[:, 1]) < HALF_WIDTH_M) & (P[:, 2] > MIN_Z_M) & ~excl
    pts = P[m] - np.array([t["x_m"], t["y_m"], 0.0])
    col = C[m]
    if len(pts) > MAX_POINTS:
        sel = np.random.default_rng(k).choice(len(pts), MAX_POINTS, replace=False)
        pts, col = pts[sel], col[sel]
    return pts, col


def voxel(pts: np.ndarray, size: float) -> np.ndarray:
    key = np.floor(pts / size).astype(np.int64)
    _, idx = np.unique(key, axis=0, return_index=True)
    return pts[np.sort(idx)]


def write_usda(path: Path, V: np.ndarray, F: np.ndarray, color=(0.46, 0.40, 0.35)) -> None:
    """An ASCII USD with one mesh under a default Xform, metres, Z up (the composer references the default prim)."""
    pts = ", ".join(f"({x:.4f}, {y:.4f}, {z:.4f})" for x, y, z in V)
    idx = ", ".join(str(i) for i in F.reshape(-1))
    counts = ", ".join("3" for _ in range(len(F)))
    text = f'''#usda 1.0
(
    defaultPrim = "Tree"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "Tree"
{{
    def Mesh "wood"
    {{
        int[] faceVertexCounts = [{counts}]
        int[] faceVertexIndices = [{idx}]
        point3f[] points = [{pts}]
        color3f[] primvars:displayColor = [({color[0]}, {color[1]}, {color[2]})]
        uniform token subdivisionScheme = "none"
        bool doubleSided = 1
    }}
}}
'''
    path.write_text(text)


# ------------------------------------------------------------------ skeleton graph
def skeleton_graph(pts: np.ndarray) -> dict:
    """Nodes of every piece: ``{"pos", "radius", "parent", "piece", "level"}`` (parent -1 at a piece's root)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components, dijkstra
    from scipy.spatial import cKDTree
    pts = voxel(pts, SKEL_VOXEL_M)
    n = len(pts)
    pairs = cKDTree(pts).query_pairs(SKEL_LINK_M, output_type="ndarray")
    pos, rad, parent, piece, level = [], [], [], [], []
    if len(pairs) == 0:
        return {"pos": np.zeros((0, 3)), "radius": np.zeros(0), "parent": np.zeros(0, int), "piece": np.zeros(0, int), "level": np.zeros(0, int)}
    w = np.linalg.norm(pts[pairs[:, 0]] - pts[pairs[:, 1]], axis=1)
    A = coo_matrix((np.r_[w, w], (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]])), shape=(n, n)).tocsr()
    n_c, comp = connected_components(A, directed=False)
    for c in range(n_c):
        idx = np.flatnonzero(comp == c)
        if len(idx) < MIN_PIECE_POINTS:
            continue
        root = idx[int(np.argmin(pts[idx, 2]))]
        geo = dijkstra(A, directed=False, indices=root)[idx]
        lv = np.floor(geo / SKEL_LEVEL_M).astype(int)
        sub = A[idx][:, idx].tocoo()
        node_of = np.full(len(idx), -1, int)
        base = len(pos)
        keys = []
        for l in np.unique(lv):
            m = np.flatnonzero(lv == l)
            inm = np.isin(sub.row, m) & np.isin(sub.col, m)
            loc = {g: i for i, g in enumerate(m)}
            B = coo_matrix((np.ones(inm.sum()), ([loc[a] for a in sub.row[inm]], [loc[b] for b in sub.col[inm]])), shape=(len(m), len(m)))
            k_c, lab = connected_components(B, directed=False)
            for cc in range(k_c):
                mem = m[lab == cc]
                P = pts[idx[mem]]
                cen = P.mean(axis=0)
                s2 = ((P - cen) ** 2).sum(axis=1).mean() if len(P) > 1 else 0.0
                r = float(np.clip(RADIUS_GAIN * np.sqrt(max(s2 - SKEL_LEVEL_M ** 2 / 12.0, 0.0)), RADIUS_MIN_M, SKEL_RADIUS_MAX_M))
                node_of[mem] = len(pos)
                pos.append(cen); rad.append(r); parent.append(-1); piece.append(c); level.append(int(l))
                keys.append(mem)
        lv_node = np.array(level[base:])
        for j, mem in enumerate(keys):
            l = lv_node[j]
            if l == lv_node.min():
                continue
            rows = np.isin(sub.row, mem)
            cand = node_of[sub.col[rows]] - base
            cand = cand[(cand >= 0) & (lv_node[cand] < l)]
            if len(cand):
                parent[base + j] = base + int(np.bincount(cand).argmax())
            else:
                lower = np.flatnonzero(lv_node < l)
                d = np.linalg.norm(np.array(pos)[base + lower] - pos[base + j], axis=1)
                if len(lower) and d.min() <= SKEL_BRIDGE_M:
                    parent[base + j] = base + int(lower[int(np.argmin(d))])
    return {"pos": np.array(pos), "radius": np.array(rad), "parent": np.array(parent, int), "piece": np.array(piece, int), "level": np.array(level, int)}


def connect_pieces(g: dict, foot_xy, views: list) -> dict:
    """Attach the pieces to the tree by image-supported bridges and drop the unsupported ones."""
    pos, parent, piece = g["pos"], g["parent"].copy(), g["piece"]
    n = len(pos)
    if n == 0:
        return dict(g, keep=np.zeros(0, bool), bridges=[], n_pieces=0, n_attached=0, n_free=0, n_dropped=0)
    pieces, counts = np.unique(piece, return_counts=True)
    roots = {p: int(np.flatnonzero((piece == p) & (parent == -1))[0]) for p in pieces}
    # the tree: the piece whose root is nearest the foot and low
    score = {p: np.hypot(*(pos[roots[p], :2] - np.asarray(foot_xy))) + 0.5 * pos[roots[p], 2] - 0.002 * c for p, c in zip(pieces, counts)}
    main = min(pieces, key=lambda p: score[p])
    accepted = (piece == main)
    bridges, n_free, n_dropped = [], 0, 0
    order = sorted([p for p in pieces if p != main], key=lambda p: -counts[np.flatnonzero(pieces == p)[0]])
    from scipy.spatial import cKDTree
    children = [[] for _ in range(n)]
    for i in range(n):
        if parent[i] >= 0:
            children[parent[i]].append(i)
    for p in order:
        r = roots[p]
        acc_idx = np.flatnonzero(accepted)
        tree = cKDTree(pos[acc_idx])
        d, j = tree.query(pos[r], k=min(BRIDGE_CANDIDATES, len(acc_idx)))
        d, j = np.atleast_1d(d), np.atleast_1d(j)
        own = _direction(pos, parent, children, r)
        attached, best = False, None
        for dk, jk in zip(d, j):
            if dk > BRIDGE_MAX_M:
                continue
            a, b = pos[acc_idx[jk]], pos[r]
            bd = (b - a) / max(dk, 1e-6)
            turn = np.degrees(np.arccos(np.clip(bd @ own, -1, 1))) if own is not None else 0.0
            if turn > BRIDGE_MAX_TURN_DEG:
                continue
            seg = a[None] + np.linspace(0, 1, BRIDGE_SAMPLES)[:, None] * (b - a)[None]
            ok, nv, mean = supported(seg, views, BRIDGE_SUPPORT, above_only=True)
            if not ok and np.isnan(mean) and dk <= BRIDGE_MAX_BLIND_M and turn <= BRIDGE_COLLINEAR_DEG:
                ok, mean = True, 0.0  # no view sees it above the horizon: a short collinear bridge is allowed
            if ok and (best is None or mean > best[0]):
                best = (mean, int(acc_idx[jk]))
        if best is not None:
            parent[r] = best[1]
            bridges.append((r, best[1]))
            accepted |= (piece == p)
            attached = True
        if not attached:
            ok, nv, _ = supported(pos[piece == p], views, PIECE_SUPPORT)
            if ok:
                accepted |= (piece == p)
                n_free += 1
            else:
                n_dropped += 1
    out = dict(g, parent=parent, keep=accepted, bridges=bridges, n_pieces=len(pieces), n_attached=len(bridges), n_free=n_free, n_dropped=n_dropped, main=int(main))
    return out


def close_gaps(g: dict) -> dict:
    """Join every free sub-tree whose root or tip lies within ``GAP_MAX_M`` of the tree. ``level`` becomes the depth from the root."""
    from scipy.spatial import cKDTree
    pos, parent, keep = g["pos"], g["parent"].copy(), g["keep"]
    n = len(pos)
    if n == 0 or "main" not in g:
        return g
    children = [[] for _ in range(n)]
    for i in range(n):
        if parent[i] >= 0:
            children[parent[i]].append(i)
    def subtree(r):
        out, st = [], [r]
        while st:
            k = st.pop(); out.append(k); st.extend(children[k])
        return out
    main_root = int(np.flatnonzero((g["piece"] == g["main"]) & (parent < 0))[0])
    attached = set(subtree(main_root))
    pending = {int(r): subtree(int(r)) for r in np.flatnonzero((parent < 0) & keep) if r != main_root}
    joins = []
    while pending:
        acc = np.array(sorted(attached)); tree = cKDTree(pos[acc])
        best = None
        for r, mem in pending.items():
            tip = max(mem, key=lambda i: g["level"][i])
            for e in (r, tip):
                d, j = tree.query(pos[e])
                if d <= GAP_MAX_M and (best is None or d < best[0]):
                    best = (float(d), int(acc[j]), e, r)
        if best is None:
            break
        d, target, e, r = best
        if e != r:  # re-root the piece at its tip: flip the parent links on the tip-to-root path
            path, k = [], e
            while k >= 0:
                path.append(k); k = parent[k]
            for a, b in zip(path[1:], path[:-1]):
                parent[a] = b
        parent[e] = target
        joins.append((e, target, d))
        attached |= set(pending.pop(r))
    children = [[] for _ in range(n)]
    for i in range(n):
        if parent[i] >= 0:
            children[parent[i]].append(i)
    level = g["level"].copy()
    for r in np.flatnonzero(parent < 0):
        level[r] = 0; st = [int(r)]
        while st:
            k = st.pop()
            for c in children[k]:
                level[c] = level[k] + 1; st.append(c)
    return dict(g, parent=parent, level=level, gaps=joins, n_free=len(pending), n_gap_joined=len(joins))


def continue_trunk(g: dict, foot, views: list) -> dict:
    """Continue the trunk through the free pieces above its end, so the upper trunk is traced wood and not a generated line.

    A bridge runs from a trunk node within ``TRUNK_CONT_ZONE_M`` of the trunk's end to the root or a tip of a free piece
    (the piece is then re-rooted there). A bridge no view sees above the horizon passes the wood test. The cheapest
    bridge (gap, turn, distance of its start from the trunk's end) is joined as a cubic Hermite curve whose points
    become nodes of the graph, and the search repeats on the new trunk chain. ``foot``: the tree's foot in the row
    frame. Returns the graph with the bridge nodes, ``trunk_joins`` and ``n_trunk_joined``."""
    from ltreesim.traced import hermite_bridge, leader_direction
    if len(g["pos"]) == 0 or "main" not in g:
        return dict(g, trunk_joins=[], n_trunk_joined=0)
    pos, rad, parent = g["pos"].copy(), g["radius"].copy(), g["parent"].copy()
    piece, level, keep = g["piece"].copy(), g["level"].copy(), g["keep"].copy()
    foot = np.asarray(foot, float)
    angle = lambda a, b: float(np.degrees(np.arccos(np.clip(float(a @ b), -1.0, 1.0))))

    def trunk_chain():
        cur = dict(g, pos=pos, radius=rad, parent=parent, piece=piece, level=level, keep=keep)
        main_root = _main_root(cur)
        ids = next((ids for _, _, ids in chains(cur, keep) if ids[0] == main_root), None) if main_root >= 0 else None
        return main_root, ids

    joins = []
    for _ in range(TRUNK_CONT_ROUNDS):
        main_root, trunk = trunk_chain()
        if trunk is None or len(trunk) < 2:
            break
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pos[trunk], axis=0), axis=1))]
        anchors = [(i, leader_direction(pos[trunk[: i + 1]])) for i in range(1, len(trunk)) if s[-1] - s[i] <= TRUNK_CONT_ZONE_M]
        top = float(pos[trunk][:, 2].max())
        n = len(pos)
        children = [[] for _ in range(n)]
        for i in range(n):
            if parent[i] >= 0:
                children[parent[i]].append(i)
        best = None
        for r in np.flatnonzero((parent < 0) & keep):
            r = int(r)
            if r == main_root:
                continue
            members, stack = [], [r]
            while stack:
                k = stack.pop(); members.append(k); stack.extend(children[k])
            if pos[members][:, 2].max() <= top:          # only what carries the trunk higher continues it
                continue
            for e in [r] + [k for k in members if not children[k] and k != r]:
                if e == r:
                    own = _direction(pos, parent, children, r)
                else:                                   # from a tip the piece leads towards its root
                    k, steps = e, 0
                    while parent[k] >= 0 and steps < 4:
                        k = parent[k]; steps += 1
                    v = pos[k] - pos[e]
                    own = v / np.linalg.norm(v) if np.linalg.norm(v) > 1e-6 else None
                for i, d in anchors:
                    j = int(trunk[i])
                    b = pos[e] - pos[j]
                    gap = float(np.linalg.norm(b))
                    if gap < 1e-6 or gap > TRUNK_CONT_GAP_M:
                        continue
                    turn = angle(b / gap, d)
                    if turn > TRUNK_CONT_TURN_DEG or (own is not None and angle(own, d) > TRUNK_CONT_PIECE_DEG):
                        continue
                    cost = gap / 0.10 + turn / 20.0 + (s[-1] - s[i]) / 0.20
                    if best is not None and cost >= best[0]:
                        continue
                    bridge = hermite_bridge(pos[j], d, pos[e], own if own is not None else b / gap, step=SKEL_LEVEL_M)
                    ok, _, mean = supported(np.vstack([bridge, pos[e][None]]) + foot, views, BRIDGE_SUPPORT, above_only=True)
                    if not ok and not np.isnan(mean):   # the photographs see the bridge and show no wood along it
                        continue
                    best = (cost, e, r, j, gap, turn, mean, bridge[1:])
        if best is None:
            break
        _, e, r, j, gap, turn, mean, bridge = best
        if e != r:                                      # re-root the piece at its tip: flip the parent links on the tip-to-root path
            path, k = [], e
            while k >= 0:
                path.append(k); k = parent[k]
            for a, b in zip(path[1:], path[:-1]):
                parent[a] = b
        m = len(bridge)                                 # the nodes between the two ends
        new = np.arange(n, n + m)
        if m:
            pos = np.vstack([pos, bridge])
            rad = np.r_[rad, np.linspace(rad[j], rad[e], m + 2)[1:-1]]
            parent = np.r_[parent, [j], new[:-1]].astype(int)
            piece = np.r_[piece, np.full(m, g["main"])].astype(int)
            level = np.r_[level, np.zeros(m, int)]
            keep = np.r_[keep, np.ones(m, bool)]
        parent[e] = int(new[-1]) if m else j
        joins.append({"from": j, "to": int(e), "gap_m": gap, "turn_deg": turn, "support": None if np.isnan(mean) else mean, "nodes": new.tolist(),
                      "on_trunk": e in set(trunk_chain()[1])})
    n = len(pos)
    children = [[] for _ in range(n)]
    for i in range(n):
        if parent[i] >= 0:
            children[parent[i]].append(i)
    for r in np.flatnonzero(parent < 0):                # the depth from the root, as ``close_gaps`` leaves it
        level[r] = 0; stack = [int(r)]
        while stack:
            k = stack.pop()
            for c in children[k]:
                level[c] = level[k] + 1; stack.append(c)
    out = dict(g, pos=pos, radius=rad, parent=parent, piece=piece, level=level, keep=keep, trunk_joins=joins, n_trunk_joined=len(joins))
    out["n_free"] = int(((parent < 0) & keep).sum()) - (1 if _main_root(out) >= 0 else 0)
    return out


def leader_limit(pts: np.ndarray, trunk: np.ndarray, foot, views: list, cell_top_m: float | None) -> dict:
    """How high the trunk may still be extended (``ltreesim.traced.extend_leader``): the lowest of three tops.

    ``cell_top_m``: the top of the tree's cell of the cloud (the layout's ``height_m``). ``axis_top_m``: the top
    (``TOP_PERCENTILE``) of the points within ``TOP_REACH_M`` of the trunk's line, continued beyond the trunk's end in
    its end direction. ``image_top_m``: the height up to which the photographs show wood along that continuation (at
    least ``MIN_VIEWS`` views at every sample, and a sample no view sees above the horizon is not refuted). ``pts`` and
    ``trunk`` (the trunk's polyline) are in the tree's frame, ``foot`` is its foot in the row frame. Returns the three
    tops and ``target_top_m``."""
    from ltreesim.traced import LEADER_MAX_M, LEADER_STEP_M, leader_direction
    trunk = np.asarray(trunk, float)
    tip, d = trunk[-1], leader_direction(trunk)
    order = np.argsort(trunk[:, 2])
    ax = np.interp(pts[:, 2], trunk[order, 2], trunk[order, 0])
    ay = np.interp(pts[:, 2], trunk[order, 2], trunk[order, 1])
    above = pts[:, 2] > tip[2]
    slope = d[:2] / max(float(d[2]), 0.5)               # beyond the end: along the end direction, no flatter than 60 degrees from the vertical
    ax = np.where(above, tip[0] + (pts[:, 2] - tip[2]) * slope[0], ax)
    ay = np.where(above, tip[1] + (pts[:, 2] - tip[2]) * slope[1], ay)
    near = np.hypot(pts[:, 0] - ax, pts[:, 1] - ay) < TOP_REACH_M
    axis_top = float(np.percentile(pts[near, 2], TOP_PERCENTILE)) if near.sum() >= TOP_MIN_POINTS else None
    n = int(round(LEADER_MAX_M / LEADER_STEP_M))
    S = tip[None] + (np.arange(1, n + 1) * LEADER_STEP_M)[:, None] * d[None]
    sup = np.array([v.sample(S + np.asarray(foot, float), above_only=True) for v in views]) if views else np.zeros((0, n))
    seen = np.isfinite(sup).sum(axis=0)
    on = (np.nan_to_num(sup, nan=0.0) >= BRIDGE_SUPPORT).sum(axis=0)
    okay = (on >= MIN_VIEWS) | (seen == 0)
    k = n if okay.all() else int(np.argmin(okay))       # the samples before the first one the photographs refute
    image_top = float(tip[2] + k * LEADER_STEP_M * d[2])
    tops = [x for x in (cell_top_m, axis_top, image_top) if x is not None]
    return {"cell_top_m": None if cell_top_m is None else float(cell_top_m), "axis_top_m": axis_top, "image_top_m": image_top,
            "target_top_m": float(min(tops))}


def smooth_positions(g: dict, keep: np.ndarray, ch: list) -> np.ndarray:
    """Taubin-smooth the node positions along every chain (anchors and tips stay)."""
    pos, parent = g["pos"].copy(), g["parent"]
    seqs = []
    for lvl, pc, ids in ch:
        a = parent[ids[0]]
        seqs.append(([int(a)] if a >= 0 and keep[a] else []) + list(ids))
    for lam in [0.5, -0.53] * SMOOTH_PASSES:
        for seq in seqs:
            if len(seq) < 3:
                continue
            P = pos[seq]
            lap = 0.5 * (P[:-2] + P[2:]) - P[1:-1]
            pos[seq[1:-1]] = P[1:-1] + lam * lap
    main = _main_root(g)
    for lvl, pc, ids in ch:
        if ids[0] == main and len(ids) >= 4:
            pos[ids] = _trunk_spline(pos[ids])
    return pos


def _main_root(g: dict) -> int:
    if "main" not in g:
        return -1
    r = np.flatnonzero((g["piece"] == g["main"]) & (g["parent"] < 0))
    return int(r[0]) if len(r) else -1


def _trunk_spline(P: np.ndarray) -> np.ndarray:
    """Least-squares cubic B-spline through the trunk nodes, a knot every ``TRUNK_KNOT_M`` of arc length."""
    from scipy.interpolate import LSQUnivariateSpline
    t = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if t[-1] < 2 * TRUNK_KNOT_M or len(P) < 8:
        return P
    knots = np.arange(TRUNK_KNOT_M, t[-1] - TRUNK_KNOT_M / 2, TRUNK_KNOT_M)
    out = P.copy()
    for d in range(3):
        try:
            out[:, d] = LSQUnivariateSpline(t, P[:, d], knots, k=3)(t)
        except Exception:  # degenerate parametrisation: keep the Taubin result
            return P
    return out


def smooth_radii(g: dict, keep: np.ndarray, ch: list) -> np.ndarray:
    """Radius profile per chain: decreasing isotonic fit, then a Gaussian along the chain."""
    rad, parent = g["radius"].copy(), g["parent"]
    for lvl, pc, ids in sorted(ch, key=lambda c: c[0]):
        r = rad[ids].astype(float)
        # PAVA for a non-increasing sequence
        vals, cnt = [], []
        for v in r:
            vals.append(v); cnt.append(1)
            while len(vals) > 1 and vals[-2] < vals[-1]:
                tot = vals[-1] * cnt[-1] + vals[-2] * cnt[-2]; c = cnt[-1] + cnt[-2]
                vals[-2:] = [tot / c]; cnt[-2:] = [c]
        r = np.repeat(vals, cnt)
        if len(r) > 2:
            x = np.arange(-3, 4); w = np.exp(-0.5 * (x / RADIUS_SIGMA) ** 2); w /= w.sum()
            r = np.convolve(np.pad(r, 3, mode="edge"), w, mode="valid")
        a = parent[ids[0]]
        if a >= 0 and keep[a]:
            r = np.minimum(r, rad[a])
        rad[ids] = np.maximum(np.minimum.accumulate(r), RADIUS_MIN_M)
    return rad


def trunk_radius(pts: np.ndarray, axis: np.ndarray) -> float | None:
    """The trunk's radius from the cloud (m): half its width across the line of sight, low on the trunk.

    ``pts`` (the tree's points) and ``axis`` (the trunk's polyline) are in the tree's frame: x along the row, the
    cameras look across it, z up. Only the points within ``TRUNK_REACH_M`` of the axis count, each measured from the
    axis at its height, so a lean adds nothing. The cameras see one side of the trunk: its width across the line of
    sight is complete, its depth is not. None when fewer than ``TRUNK_SLABS`` slabs hold enough points."""
    order = np.argsort(axis[:, 2])
    az = axis[order, 2]
    dx = pts[:, 0] - np.interp(pts[:, 2], az, axis[order, 0])
    dy = pts[:, 1] - np.interp(pts[:, 2], az, axis[order, 1])
    near = np.hypot(dx, dy) < TRUNK_REACH_M
    widths = []
    for lo in np.arange(TRUNK_BAND_M[0], TRUNK_BAND_M[1] - 1e-9, TRUNK_SLAB_M):
        m = near & (pts[:, 2] >= lo) & (pts[:, 2] < lo + TRUNK_SLAB_M)
        if m.sum() >= TRUNK_SLAB_POINTS:
            widths.append(np.percentile(dx[m], TRUNK_WIDTH_PERCENTILES[1]) - np.percentile(dx[m], TRUNK_WIDTH_PERCENTILES[0]))
    if len(widths) < TRUNK_SLABS:
        return None
    return float(0.5 * np.percentile(widths, TRUNK_SLAB_PERCENTILE) / TRUNK_WIDTH_COVER)


def taper(g: dict) -> np.ndarray:
    """Radii monotone from each root outward and median-smoothed along chains. A root's own radius comes from the few
    points nearest the piece's lowest one and would cap the whole piece, so it is first raised to the median of the
    ``ROOT_NODES`` nodes up its main line."""
    pos, rad, parent = g["pos"], g["radius"].copy(), g["parent"]
    n = len(pos)
    children = [[] for _ in range(n)]
    for i in range(n):
        if parent[i] >= 0:
            children[parent[i]].append(i)
    for i in np.flatnonzero(parent < 0):
        line, k = [], i
        while children[k] and len(line) < ROOT_NODES:
            k = children[k][0]
            line.append(rad[k])
        if line:
            rad[i] = max(rad[i], float(np.median(line)))
    order = []
    for i in np.flatnonzero(parent < 0):
        stack = [i]
        while stack:
            k = stack.pop(); order.append(k); stack.extend(children[k])
    for k in order:
        if parent[k] >= 0:
            rad[k] = min(rad[k], rad[parent[k]])
    sm = rad.copy()
    for k in range(n):
        vals = [rad[k]] + ([rad[parent[k]]] if parent[k] >= 0 else []) + [rad[c] for c in children[k][:1]]
        sm[k] = float(np.median(vals))
    return np.minimum(sm, rad.max())


def _ahead(pos, children, size, c, steps=CONT_LOOKAHEAD):
    """The node ``steps`` nodes down ``c``'s largest-subtree path (the direction from a node's parent points at it)."""
    k = c
    for _ in range(steps - 1):
        if not children[k]:
            break
        k = max(children[k], key=lambda j: size[j])
    return k


def chains(g: dict, keep: np.ndarray) -> list:
    """Root-to-tip chains as ``(level, parent_chain, node ids)``. At a junction the chain continues into the child that
    keeps its direction best, weighted by the size of its subtree. The trunk also prefers the vertical child."""
    parent, pos = g["parent"], g["pos"]
    main_root = int(np.flatnonzero((g["piece"] == g.get("main", -1)) & (parent < 0))[0]) if "main" in g and np.any((g["piece"] == g["main"]) & (parent < 0)) else -1
    n = len(parent)
    children = [[] for _ in range(n)]
    for i in range(n):
        if keep[i] and parent[i] >= 0 and keep[parent[i]]:
            children[parent[i]].append(i)
    size = np.ones(n, int)
    roots = [i for i in range(n) if keep[i] and (parent[i] < 0 or not keep[parent[i]])]
    post = []
    for r in roots:
        st = [r]
        while st:
            k = st.pop(); post.append(k); st.extend(children[k])
    for i in reversed(post):
        if parent[i] >= 0 and keep[parent[i]]:
            size[parent[i]] += size[i]
    out = []
    stack = [(r, 0, -1) for r in roots]
    log_max = np.log(max(size.max(), 2))
    while stack:
        start, level, pc = stack.pop()
        trunk = start == main_root
        ids = [start]
        k = start
        while children[k]:
            kids = children[k]
            if len(kids) == 1:
                k = kids[0]; ids.append(k); continue
            back = ids[max(0, len(ids) - 1 - CONT_LOOKAHEAD)]
            d_in = pos[k] - pos[back]
            nrm = np.linalg.norm(d_in)
            d_in = d_in / nrm if nrm > 1e-6 else (np.array([0.0, 0.0, 1.0]) if trunk else None)
            best, best_s = None, -np.inf
            for c in kids:
                d_out = pos[_ahead(pos, children, size, c)] - pos[k]
                nrm = np.linalg.norm(d_out)
                d_out = d_out / nrm if nrm > 1e-6 else np.zeros(3)
                sc = CONT_SIZE_W * np.log(size[c]) / log_max
                if d_in is not None:
                    sc += float(d_in @ d_out)
                if trunk:
                    sc += CONT_UP_W * float(d_out[2])
                if sc > best_s:
                    best, best_s = c, sc
            for c in kids:
                if c != best:
                    stack.append((c, level + 1, len(out)))
            k = best; ids.append(k)
        out.append((level, pc, ids))
    return out


# ------------------------------------------------------------------ export
def export_tree(g: dict, keep: np.ndarray, ch: list, trunk_radius_m: float | None = None):
    """The skeleton as a tree file: the trunk chain as organ 0, every other chain a branch, free pieces unattached. The
    trunk's first radius is ``trunk_radius_m`` (the measured one the completion anchors every radius to) when given.
    Returns ``(tree, traced_top_m)``."""
    pos, rad, parent = g["pos"], g["radius"], g["parent"]
    main_root = next((i for i, (lvl, pc, ids) in enumerate(ch) if lvl == 0 and g["piece"][ids[0]] == g.get("main", -1)), None)
    if main_root is None:
        return None, 0.0
    ids = ch[main_root][2]
    base = pos[ids[0]]
    d = pos[ids[min(len(ids) - 1, 5)]] - base  # continue the trunk's base direction to the ground, not a vertical stub
    foot = base - d / d[2] * base[2] if d[2] > 0.5 * np.linalg.norm(d) and base[2] > 0 else np.array([base[0], base[1], 0.0])
    tp = np.vstack([[foot[0], foot[1], 0.0], pos[ids]])
    tree = treefile.Tree()
    tree.add("trunk", None, None, tp.round(4), np.r_[rad[ids[0]] if trunk_radius_m is None else trunk_radius_m, rad[ids]].round(4))
    organ_of = {main_root: 0}
    order = sorted(range(len(ch)), key=lambda i: ch[i][0])  # parents (lower chain level) first
    for i in order:
        lvl, pc, cids = ch[i]
        if i == main_root:
            continue
        a = parent[cids[0]]
        free = pc not in organ_of and not (a >= 0 and keep[a])
        if free:
            P = pos[cids]; R = rad[cids]; par, at = None, None
        else:
            if pc not in organ_of:
                continue
            P = np.vstack([pos[a], pos[cids]]); R = np.r_[rad[cids[0]], rad[cids]]
            par = organ_of[pc]
            at = treefile.fraction_at(tree.pts(par), P[0])
        if len(P) < 2:
            P = np.vstack([P, P[-1] + [0, 0, 0.01]]); R = np.r_[R, R[-1]]
        P, R = P.round(4), R.round(4)
        organ_of[i] = tree.add("branch", par, at, P, R, snap=par is not None)
    return tree, float(tp[:, 2].max())


# ------------------------------------------------------------------ surface
def _smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b + (a - b) * h - k * h * (1.0 - h)


def _chain_curve(P: np.ndarray, R: np.ndarray, step: float = CURVE_STEP_M):
    """A cubic spline through the chain's nodes sampled every ``step`` (linear for short chains), with the radii interpolated."""
    from scipy.interpolate import splprep, splev
    d = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-4]
    P, R = P[d], R[d]
    if len(P) == 1:
        return P, R
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1); u = np.r_[0, np.cumsum(seg)]; L = u[-1]
    n = max(int(np.ceil(L / step)) + 1, 2)
    t = np.linspace(0, L, n)
    if len(P) >= 4:
        tck, _ = splprep(P.T, u=u, s=0.0, k=3)
        Q = np.stack(splev(t, tck), -1)
    else:
        Q = np.stack([np.interp(t, u, P[:, i]) for i in range(3)], -1)
    return Q, np.interp(t, u, R)


def smooth_mesh(pos, rad, parent, keep, ch, grid=GRID_M):
    """One closed mesh: spline tubes per chain, joined by a smooth union, marching cubes on the signed distance grid."""
    from skimage.measure import marching_cubes
    if not keep.any():
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    kp = pos[keep]; kr = rad[keep]
    lo = kp.min(0) - kr.max() - 4 * grid; hi = kp.max(0) + kr.max() + 4 * grid
    shape = np.ceil((hi - lo) / grid).astype(int) + 1
    sdf = np.full(shape, FAR_M, np.float32)
    for lvl, pc, ids in ch:
        a = parent[ids[0]]
        seq = ([int(a)] if a >= 0 and keep[a] else []) + list(ids)
        R = rad[seq].copy()
        if len(seq) > len(ids):
            R[0] = rad[ids[0]]  # the child tube starts on the parent's axis with its own radius
        Q, Rq = _chain_curve(pos[seq], R)
        m = Rq.max() + 3 * grid
        i0 = np.maximum(np.floor((Q.min(0) - m - lo) / grid).astype(int), 0)
        i1 = np.minimum(np.ceil((Q.max(0) + m - lo) / grid).astype(int) + 1, shape)
        if np.any(i1 <= i0):
            continue
        loc = np.full(i1 - i0, FAR_M, np.float32)
        llo = lo + i0 * grid
        segs = [(Q[j], Q[j + 1], Rq[j], Rq[j + 1]) for j in range(len(Q) - 1)] or [(Q[0], Q[0] + 1e-4, Rq[0], Rq[0])]
        for a_, b_, ra, rb in segs:
            mm = max(ra, rb) + 2 * grid
            j0 = np.maximum(np.floor((np.minimum(a_, b_) - mm - llo) / grid).astype(int), 0)
            j1 = np.minimum(np.ceil((np.maximum(a_, b_) + mm - llo) / grid).astype(int) + 1, loc.shape)
            if np.any(j1 <= j0):
                continue
            gx, gy, gz = [llo[d] + grid * np.arange(j0[d], j1[d]) for d in range(3)]
            X, Y, Z = np.meshgrid(gx, gy, gz, indexing="ij")
            G = np.stack([X, Y, Z], -1)
            dv = b_ - a_; L2 = float(dv @ dv)
            t = np.clip(((G - a_) @ dv) / max(L2, 1e-9), 0, 1)
            C = a_ + t[..., None] * dv
            dist = np.linalg.norm(G - C, axis=-1) - (ra + t * (rb - ra))
            sub = loc[j0[0]:j1[0], j0[1]:j1[1], j0[2]:j1[2]]
            np.minimum(sub, dist.astype(np.float32), out=sub)
        k = float(np.clip(R[0], BLEND_MIN_M, BLEND_MAX_M))
        sub = sdf[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]]
        sub[...] = _smin(sub, loc, k)
    V, F, _, _ = marching_cubes(sdf, level=0.0, spacing=(grid, grid, grid))
    V = V + lo
    if MESH_SMOOTH_ITERS > 0:
        import open3d as o3d
        m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
        m = m.filter_smooth_taubin(number_of_iterations=MESH_SMOOTH_ITERS)
        V, F = np.asarray(m.vertices), np.asarray(m.triangles)
    return V, F


# ------------------------------------------------------------------ one tree
def build_tree(k: int, t: dict, trees: list, P: np.ndarray, C: np.ndarray, cams: list, cache: dict, out: Path, log_name: str = "") -> dict:
    """Tree ``k`` of ``trees`` as a skeleton, in the row frame and in metres. ``P`` comes with the trellis and the ground
    already removed. Writes ``out/{skeleton.json, tree_skeleton.json, skeleton.usd, skeleton_meta.json}``. Returns the
    statistics, or None."""
    pts, _ = tree_points(P, C, trees, k, np.zeros(len(P), bool))
    if len(pts) < 50:
        return None
    foot = np.array([t["x_m"], t["y_m"], 0.0])
    g = skeleton_graph(pts)
    views = views_for(t["x_m"], cams, np.zeros(3), cache)
    g_world = dict(g, pos=g["pos"] + foot)             # the bridge test projects row-frame points
    g_world = connect_pieces(g_world, foot[:2], views)
    g = dict(g_world, pos=g_world["pos"] - foot)
    g = close_gaps(g)
    g = continue_trunk(g, foot, views)                  # adds the bridge nodes: ``keep`` is read after it
    keep = g["keep"]
    g["radius"] = taper(g)
    ch = chains(g, keep)
    g["pos"] = smooth_positions(g, keep, ch)
    g["radius"] = smooth_radii(g, keep, ch)
    V, F = smooth_mesh(g["pos"], g["radius"], g["parent"], keep, ch)
    out.mkdir(parents=True, exist_ok=True)
    write_usda(out / "skeleton.usd", V, F)
    stats = {"n_points": int(len(pts)), "n_nodes": int(len(g["pos"])), "n_kept": int(keep.sum()), "n_pieces": g["n_pieces"],
             "n_attached": g["n_attached"], "n_free": g["n_free"], "n_dropped": g["n_dropped"], "n_gap_joined": g.get("n_gap_joined", 0),
             "n_trunk_joined": g.get("n_trunk_joined", 0), "n_views": len(views),
             "n_vertices": int(len(V)), "n_faces": int(len(F)), "top_m": float(g["pos"][keep, 2].max()) if keep.any() else 0.0}
    main = _main_root(g)
    trunk_ids = next((ids for _, _, ids in ch if ids[0] == main), None)
    r_trunk = trunk_radius(pts, g["pos"][trunk_ids]) if trunk_ids is not None and len(trunk_ids) >= 2 else None
    stats["trunk_radius_m"] = r_trunk           # None: no width could be read. The row's median stands in (``treebuild``).
    skel = {"foot": foot.tolist(), "nodes": g["pos"].round(4).tolist(), "radius": g["radius"].round(4).tolist(), "parent": g["parent"].tolist(),
            "keep": keep.tolist(), "piece": g["piece"].tolist(), "bridges": g["bridges"], "gaps": g.get("gaps", []), "trunk_joins": g.get("trunk_joins", []),
            "chains": [{"level": l, "parent_chain": pc, "nodes": ids} for l, pc, ids in ch], "stats": stats}
    (out / "skeleton.json").write_text(json.dumps(skel))
    tree, traced_top = export_tree(g, keep, ch, trunk_radius_m=r_trunk)
    if tree is None:
        (out / "tree_skeleton.json").unlink(missing_ok=True)
        return None
    tree.save(out / "tree_skeleton.json")
    stats["traced_top_m"] = traced_top
    stats["leader_limit"] = leader_limit(pts, tree.pts(0), foot, views, t.get("height_m"))
    stats["target_top_m"] = stats["leader_limit"]["target_top_m"]      # what the completion may extend the trunk to
    stats["unattached"] = len(tree.unattached())
    (out / "skeleton_meta.json").write_text(json.dumps(stats))
    log.info("%s tree %2d: %d pts -> %d nodes in %d pieces: %d bridged, %d gap-joined, %d free, %d dropped; %d faces, top %.2f m, trunk radius %s", log_name, k,
             stats["n_points"], stats["n_nodes"], stats["n_pieces"], stats["n_attached"], stats["n_gap_joined"], stats["n_free"], stats["n_dropped"], stats["n_faces"], stats["top_m"],
             f"{100 * r_trunk:.1f} cm" if r_trunk is not None else "not read")
    return stats
