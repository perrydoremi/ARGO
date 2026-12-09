"""USD authoring helpers shared by the tree modules: attributes and API schemas, quaternions and link frames, meshes and matte preview materials."""

from __future__ import annotations

import math

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt


def set_attr(prim: Usd.Prim, name: str, type_name, value, custom: bool = False):
    """Create the attribute if needed and set it."""
    attr = prim.GetAttribute(name)
    if not attr:
        attr = prim.CreateAttribute(name, type_name, custom=custom)
    attr.Set(value)
    return attr


def apply_named_api(prim: Usd.Prim, api_name: str):
    """Apply a (possibly PhysX) API schema by name without needing its module.

    ``AddAppliedSchema`` authors the name into the layer's ``apiSchemas`` list
    op even when the schema is not registered in this process (plain
    ``usd-core``). It composes normally once Isaac's PhysX schema plugin is
    loaded.
    """
    try:
        from pxr import PhysxSchema  # noqa: F401

        cls = getattr(PhysxSchema, api_name, None)
        if cls is not None:
            cls.Apply(prim)
            return
    except ImportError:
        pass
    prim.AddAppliedSchema(api_name)


def matrix_to_quat(R: np.ndarray) -> Gf.Quatd:
    """Unit quaternion of a proper rotation matrix (columns = rotated axes)."""
    m = np.asarray(R, dtype=float)
    tr = float(np.trace(m))
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w, x, y, z = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w, x, y, z = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
    return Gf.Quatd(w, Gf.Vec3d(x, y, z)).GetNormalized()


def quat_to_matrix(q) -> np.ndarray:
    """Rotation matrix (world = R @ local) of a ``Gf.Quatd``."""
    w = float(q.GetReal())
    x, y, z = (float(c) for c in q.GetImaginary())
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rest_frame_quat(direction) -> Gf.Quatd:
    """Shortest-arc rotation taking +X onto ``direction`` (unit)."""
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    x = np.array([1.0, 0.0, 0.0])
    c = float(np.dot(x, d))
    if c > 1.0 - 1e-12:
        return Gf.Quatd(1.0, Gf.Vec3d(0, 0, 0))
    if c < -1.0 + 1e-12:
        return Gf.Quatd(0.0, Gf.Vec3d(0, 0, 1))  # 180 deg about Z
    axis = np.cross(x, d)
    s = math.sqrt((1.0 + c) * 2.0)
    return Gf.Quatd(s / 2.0, Gf.Vec3d(*(axis / s))).GetNormalized()


def rotate(q: Gf.Quatd, v) -> np.ndarray:
    """``v`` rotated by ``q``."""
    out = q.Transform(Gf.Vec3d(*[float(c) for c in v]))
    return np.array([out[0], out[1], out[2]])


def author_mesh(stage, path: str, points: np.ndarray, faces: np.ndarray, color,
                double_sided: bool = False, face_colors=None, st=None) -> UsdGeom.Mesh:
    """Triangle mesh with a constant ``displayColor``, or one colour per face
    (``face_colors[F, 3]``, ``uniform`` interpolation). Texture coordinates are
    optional: ``st[V, 2]`` per vertex, or ``st[F, 3, 2]`` per face corner
    (``faceVarying``, for a seam around a tube)."""
    points = np.asarray(points, dtype=np.float32)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(
        np.ascontiguousarray(np.asarray(faces, dtype=np.int32).reshape(-1))))
    if face_colors is not None and len(face_colors):
        primvar = mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.uniform)
        primvar.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(np.asarray(face_colors, dtype=np.float32))))
    else:
        mesh.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*[float(c) for c in color])]))
    if st is not None and len(st):
        st = np.asarray(st, dtype=np.float32)
        interp = UsdGeom.Tokens.faceVarying if st.ndim == 3 else UsdGeom.Tokens.vertex
        uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, interp)
        uv.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(st.reshape(-1, 2))))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(bool(double_sided))
    lo, hi = points.min(axis=0), points.max(axis=0)
    mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))]))
    return mesh


def preview_material(stage: Usd.Stage, path: str, color=(0.16, 0.10, 0.05), roughness: float = 0.9):
    """Matte UsdPreviewSurface in one colour (displayColor alone goes through a bright default shader in RTX)."""
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(*[float(c) for c in color])
    )
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("specular", Sdf.ValueTypeNames.Float).Set(0.1)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def texture_material(stage: Usd.Stage, path: str, texture, roughness: float = 0.9, wrap: str = "repeat"):
    """Matte UsdPreviewSurface whose diffuse colour is the sRGB ``texture`` read at the mesh's ``st`` (an asset path
    as the layer should reference it: relative or absolute)."""
    mat = UsdShade.Material.Define(stage, path)
    reader = UsdShade.Shader.Define(stage, f"{path}/stReader")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex = UsdShade.Shader.Define(stage, f"{path}/Texture")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(texture))
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set(wrap)
    tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set(wrap)
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.CreateOutput("result", Sdf.ValueTypeNames.Float2))
    shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("specular", Sdf.ValueTypeNames.Float).Set(0.1)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def color_material(stage, looks_path: str, name: str, color, roughness: float = 0.8):
    """One matte preview material per (name, colour) under ``looks_path``, created on first use."""
    path = f"{looks_path}/{name}_" + "_".join(f"{int(round(float(c) * 255)):03d}" for c in color)
    if not UsdShade.Material.Get(stage, path):
        preview_material(stage, path, color, roughness=roughness)
    return UsdShade.Material.Get(stage, path)
