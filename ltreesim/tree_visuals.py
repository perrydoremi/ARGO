"""Cut the generated tree mesh into per-link pieces.

``tree.usd`` holds one welded mesh per organ (``/tree/wood``, ``/tree/leaves``, ``/tree/fruits``, ``/tree/flowers``). An organ drawn with an asset (``ltreesim.assets``) is instead an ``Xform`` holding meshes (the stems or pedicels) and one referenced instance per organ. Each mesh is cut into per-link pieces authored under ``links/L<k>`` in the link's rest frame. At rest the pieces recompose ``tree.usd``, and under wind each piece moves rigidly with its link. Each instance is re-referenced under the link nearest to it, in the link frame.

Wood faces go to the link whose capsule surface is nearest the face centroid. Leaves, fruits and flowers are grouped into connected components first, and each component goes to the link nearest its centroid, so an organ is never split across a joint.

Requires ``pxr`` (usd-core) and numpy only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt

from .assets import reference_asset, referenced_instances, to_frame
from .usd import author_mesh, color_material, quat_to_matrix, rest_frame_quat, set_attr

ORGANS = ("wood", "leaves", "fruits", "flowers")
#: Organs assigned per connected component instead of per face.
COMPONENT_ORGANS = ("leaves", "fruits", "flowers")
DEFAULT_COLORS = {"wood": (0.35, 0.23, 0.12), "leaves": (0.35, 0.71, 0.12), "fruits": (0.85, 0.08, 0.08), "flowers": (0.98, 0.94, 0.95)}


@dataclass
class MeshData:
    points: np.ndarray          # [N, 3]
    faces: np.ndarray           # [M, 3] int (triangles)
    color: tuple = (0.5, 0.5, 0.5)
    instances: list = field(default_factory=list)   # (name, asset path, translate, rotation, scale) of referenced organs
    st: np.ndarray | None = None                    # [M, 3, 2] texture coordinates per face corner, when authored


# ------------------------------------------------------------------ loading


def _triangulate(counts: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Fan-triangulate polygons. Returns [M, 3]."""
    if counts.size and np.all(counts == 3):
        return indices.reshape(-1, 3)
    tris = []
    pos = 0
    for c in counts:
        poly = indices[pos:pos + c]
        for i in range(1, c - 1):
            tris.append((poly[0], poly[i], poly[i + 1]))
        pos += c
    return np.asarray(tris, dtype=np.int64).reshape(-1, 3)


def _mesh_arrays(prim, xform=None):
    """(points, triangles) of a Mesh prim, with ``xform`` (4x4, row-vector convention) applied."""
    mesh = UsdGeom.Mesh(prim)
    pts = np.asarray(mesh.GetPointsAttr().Get() or [], dtype=float).reshape(-1, 3)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], dtype=np.int64)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=np.int64)
    if not pts.size or not counts.size:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    if xform is not None:
        pts = pts @ xform[:3, :3] + xform[3, :3]
    return pts, _triangulate(counts, indices)


def _mesh_st(prim, n_faces: int):
    """``st[F, 3, 2]`` of a triangle mesh whose ``st`` primvar is faceVarying (or per vertex), else None."""
    pv = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
    if not pv or pv.Get() is None:
        return None
    st = np.asarray(pv.Get(), dtype=np.float32).reshape(-1, 2)
    idx = pv.GetIndices()
    if idx:
        st = st[np.asarray(idx, dtype=np.int64)]
    if pv.GetInterpolation() == UsdGeom.Tokens.faceVarying and len(st) == 3 * n_faces:
        return st.reshape(n_faces, 3, 2)
    if pv.GetInterpolation() == UsdGeom.Tokens.vertex:
        indices = np.asarray(UsdGeom.Mesh(prim).GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        if len(indices) == 3 * n_faces:
            return st[indices].reshape(n_faces, 3, 2)
    return None


def load_tree_meshes(tree_usd, organs=ORGANS, root: str = "/tree") -> dict:
    """``{organ: MeshData}`` for the organ meshes present in a variant's ``tree.usd``: ``/tree/<organ>`` as a mesh,
    or as an ``Xform`` whose child meshes are merged and whose referenced children are listed as ``instances``."""
    stage = tree_usd if isinstance(tree_usd, Usd.Stage) else Usd.Stage.Open(str(tree_usd))
    if stage is None:
        raise FileNotFoundError(f"cannot open {tree_usd}")
    out = {}
    for organ in organs:
        prim = stage.GetPrimAtPath(f"{root}/{organ}")
        if not prim:
            continue
        color = DEFAULT_COLORS[organ]
        if prim.IsA(UsdGeom.Mesh):
            pts, faces = _mesh_arrays(prim)
            if not pts.size:
                continue
            dc = UsdGeom.Mesh(prim).GetDisplayColorAttr().Get()
            if dc:
                color = tuple(float(c) for c in dc[0])
            out[organ] = MeshData(points=pts, faces=faces, color=color, st=_mesh_st(prim, len(faces)))
        elif prim.IsA(UsdGeom.Xform):
            parts = []
            for child in prim.GetChildren():
                if child.IsA(UsdGeom.Mesh):
                    local = np.array(UsdGeom.Xformable(child).GetLocalTransformation(), dtype=float)
                    pts, faces = _mesh_arrays(child, local)
                    if pts.size:
                        parts.append((pts, faces))
                        dc = UsdGeom.Mesh(child).GetDisplayColorAttr().Get()
                        if dc and len(parts) == 1:
                            color = tuple(float(c) for c in dc[0])
            instances = referenced_instances(prim)
            if not parts and not instances:
                continue
            if parts:
                off = np.cumsum([0] + [len(p) for p, _ in parts[:-1]])
                pts = np.concatenate([p for p, _ in parts])
                faces = np.concatenate([f + o for (_, f), o in zip(parts, off)])
            else:
                pts, faces = np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
            out[organ] = MeshData(points=pts, faces=faces, color=color, instances=instances)
    return out


# --------------------------------------------------------------- assignment


def connected_components(faces: np.ndarray, n_points: int) -> np.ndarray:
    """Component id per face, by union-find. Faces sharing a vertex are connected."""
    parent = np.arange(n_points)

    def find(i):
        root = i
        while parent[root] != root:
            root = parent[root]
        while parent[i] != root:  # path compression
            parent[i], i = root, parent[i]
        return root

    for a, b, c in faces:
        ra, rb, rc = find(a), find(b), find(c)
        parent[rb] = ra
        parent[rc] = ra
    roots = np.array([find(int(f[0])) for f in faces])
    _, comp = np.unique(roots, return_inverse=True)
    return comp


def nearest_link(points: np.ndarray, segments: list, chunk: int = 2048) -> np.ndarray:
    """Index of the segment whose capsule *surface* is nearest to each point."""
    a = np.array([s.p0 for s in segments], dtype=float)
    b = np.array([s.p1 for s in segments], dtype=float)
    r = np.array([s.radius for s in segments], dtype=float)
    ab = b - a
    ab2 = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-18)
    out = np.empty(len(points), dtype=np.int64)
    for start in range(0, len(points), chunk):
        p = np.asarray(points[start:start + chunk], dtype=float)
        ap = p[:, None, :] - a[None, :, :]                       # [P, S, 3]
        t = np.clip(np.einsum("psk,sk->ps", ap, ab) / ab2[None, :], 0.0, 1.0)
        closest = a[None, :, :] + t[:, :, None] * ab[None, :, :]
        d = np.linalg.norm(p[:, None, :] - closest, axis=2) - r[None, :]
        out[start:start + chunk] = np.argmin(d, axis=1)
    return out


def assign_faces(mesh: MeshData, segments: list, per_component: bool) -> np.ndarray:
    """Segment index per face."""
    centroids = mesh.points[mesh.faces].mean(axis=1)
    if not per_component:
        return nearest_link(centroids, segments)
    comp = connected_components(mesh.faces, len(mesh.points))
    n_comp = int(comp.max()) + 1 if comp.size else 0
    sums = np.zeros((n_comp, 3))
    np.add.at(sums, comp, centroids)
    counts = np.bincount(comp, minlength=n_comp).astype(float)
    comp_link = nearest_link(sums / counts[:, None], segments)
    return comp_link[comp]


def split_by_link(mesh: MeshData, assignment: np.ndarray) -> dict:
    """``{segment index: (points, faces, st)}`` with per-piece vertex re-indexing (``st`` None without texture
    coordinates)."""
    pieces = {}
    for link in np.unique(assignment):
        sel = assignment == link
        faces = mesh.faces[sel]
        used, inverse = np.unique(faces.reshape(-1), return_inverse=True)
        pieces[int(link)] = (mesh.points[used], inverse.reshape(-1, 3), mesh.st[sel] if mesh.st is not None else None)
    return pieces


# ------------------------------------------------------------------ frames


def link_frames(segments: list) -> list:
    """``(midpoint, R)`` per segment: the authored link Xform (translate + orient)."""
    return [(np.asarray(s.midpoint, dtype=float), quat_to_matrix(rest_frame_quat(s.direction)))
            for s in segments]


def to_link_frame(points: np.ndarray, frame) -> np.ndarray:
    mid, R = frame
    return (np.asarray(points, dtype=float) - mid) @ R      # R^T (p - mid)


# ---------------------------------------------------------------- authoring


def attach_visuals(stage, result, meshes: dict, looks_path: str, organs=ORGANS,
                   hide_colliders: bool = True, bark_material=None) -> dict:
    """Author per-link pieces of ``meshes`` under ``result``'s links, and re-reference each organ instance under
    the link nearest to it (``links/L<k>/<organ>_<name>``, in the link frame).

    Returns ``{organ: pieces}`` counts plus ``faces`` (and ``instances``) per organ. Wood pieces bind
    ``bark_material`` (or a matte preview material in the mesh's colour). Leaf, flower and fruit pieces get a matte
    material in their display colour so RTX does not fall back to its bright default shader.
    """
    segments = result.segments
    frames = link_frames(segments)
    counts = {}
    for organ in organs:
        mesh = meshes.get(organ)
        if mesh is None or (not len(mesh.faces) and not mesh.instances):
            continue
        pieces = {}
        if len(mesh.faces):
            assignment = assign_faces(mesh, segments, per_component=organ in COMPONENT_ORGANS)
            pieces = split_by_link(mesh, assignment)
            if organ == "wood" and bark_material is not None:
                material = bark_material
            else:
                material = color_material(stage, looks_path, organ.capitalize(), mesh.color)
            for link, (pts, faces, st) in pieces.items():
                prim_path = f"{result.link_paths[link]}/{organ}"
                piece = author_mesh(stage, prim_path, to_link_frame(pts, frames[link]), faces,
                                    mesh.color, double_sided=organ in ("leaves", "flowers"), st=st)
                UsdShade.MaterialBindingAPI.Apply(piece.GetPrim()).Bind(material)
                set_attr(piece.GetPrim(), "orchard:organ", Sdf.ValueTypeNames.String, organ, custom=True)
        placed = 0
        if mesh.instances:
            links = nearest_link(np.array([t for _, _, t, _, _ in mesh.instances], dtype=float), segments)
            for (name, asset, t, R, scale), link in zip(mesh.instances, links):
                mid, R_link = frames[int(link)]
                t_local, R_local = to_frame(mid, R_link, t, R)
                prim = reference_asset(stage, f"{result.link_paths[int(link)]}/{organ}_{name}", asset, t_local, R_local, scale)
                set_attr(prim, "orchard:organ", Sdf.ValueTypeNames.String, organ, custom=True)
                placed += 1
        counts[organ] = {"pieces": len(pieces), "faces": int(len(mesh.faces))}
        if placed:
            counts[organ]["instances"] = placed
    if hide_colliders and counts:
        for path in result.link_paths:
            geom = stage.GetPrimAtPath(f"{path}/geom")
            if geom:
                UsdGeom.Imageable(geom).CreatePurposeAttr().Set(UsdGeom.Tokens.guide)
    root = stage.GetPrimAtPath(result.root_path)
    set_attr(root, "orchard:visualPieces", Sdf.ValueTypeNames.String,
              ",".join(f"{k}:{v['pieces']}" for k, v in counts.items()), custom=True)
    set_attr(root, "orchard:collidersHidden", Sdf.ValueTypeNames.Bool,
              bool(hide_colliders and counts), custom=True)
    return counts


# ---------------------------------------------------------------- semantics


def apply_semantics(prim, label: str, kind: str = "class") -> None:
    """Label ``prim`` for Replicator in both semantics schemas: the ``SemanticsAPI`` instance ``kind`` and the
    USD 24.11+ ``SemanticsLabelsAPI``, authored by name where usd-core lacks the schema."""
    prim.AddAppliedSchema(f"SemanticsAPI:{kind}")
    set_attr(prim, f"semantic:{kind}:params:semanticType", Sdf.ValueTypeNames.String, kind)
    set_attr(prim, f"semantic:{kind}:params:semanticData", Sdf.ValueTypeNames.String, label)
    try:
        from pxr import UsdSemantics

        UsdSemantics.LabelsAPI.Apply(prim, kind).CreateLabelsAttr(Vt.TokenArray([label]))
    except ImportError:
        prim.AddAppliedSchema(f"SemanticsLabelsAPI:{kind}")
        set_attr(prim, f"semantics:labels:{kind}", Sdf.ValueTypeNames.TokenArray, [label])
