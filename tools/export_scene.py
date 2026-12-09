#!/usr/bin/env python
"""Export a scene as one folder that opens on any machine.

    python tools/export_scene.py outputs/o-sunny_row1/scenes/t0_default/scene.usd exported/t0_default [--zip]

A built ``scene.usd`` names its trees, textures and shaders by absolute paths, so it opens only in the checkout that
built it. This copies the scene and every file it uses into the output folder and rewrites the paths as relative ones:
``scene.usd`` at the top, the files it needs under ``assets/``. Copy or send the folder (``--zip`` also writes
``<folder>.zip``) and open its ``scene.usd`` in Isaac Sim (File > Open). Run it in the driver environment (``.venv``).
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from pxr import Sdf, UsdUtils

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSETS = "assets"


def real(path) -> str:
    return os.path.realpath(str(path))


def destinations(root_layer: str, files: list) -> dict:
    """``source file -> path inside the export``: the scene at the top, files of the checkout under ``assets/`` at their
    path in the checkout, any other file under ``assets/external/<n>_<folder>/``."""
    dest = {root_layer: Path(Path(root_layer).name)}
    project = real(PROJECT_ROOT)
    external: dict = {}
    for f in sorted(files):
        if f in dest:
            continue
        if os.path.commonpath([project, f]) == project:
            dest[f] = Path(ASSETS) / os.path.relpath(f, project)
        else:
            folder = os.path.dirname(f)
            n = external.setdefault(folder, len(external))
            dest[f] = Path(ASSETS) / "external" / f"{n}_{os.path.basename(folder)}" / os.path.basename(f)
    return dest


def relative(target: Path, layer_file: Path) -> str:
    """``target`` as a path anchored at the folder of ``layer_file``."""
    rel = os.path.relpath(target, layer_file.parent).replace(os.sep, "/")
    return rel if rel.startswith(".") else "./" + rel


def localise(source_layer, copy: Path, out: Path, dest: dict) -> None:
    """Rewrite every asset path of the copied layer ``copy`` to the exported file it stands for. A path that names no
    file of the scene (a shader of Isaac Sim's library such as ``OmniPBR.mdl``) is kept."""
    layer = Sdf.Layer.FindOrOpen(str(copy))

    def remap(path: str) -> str:
        if not path:
            return path
        target = dest.get(real(source_layer.ComputeAbsolutePath(path)))
        return relative(out / target, copy) if target is not None else path

    UsdUtils.ModifyAssetPaths(layer, remap)
    layer.Save()


def dependencies(scene: Path) -> tuple:
    """(layers, other files, unresolved paths) of a scene. The library's warnings about the unresolved ones are held back."""
    quiet = UsdUtils.CoalescingDiagnosticDelegate()
    found = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(scene)))
    quiet.TakeUncoalescedDiagnostics()
    return found


def export(scene: Path, out: Path) -> dict:
    scene, out = Path(real(scene)), Path(os.path.abspath(out))
    if not scene.is_file():
        raise SystemExit(f"no such scene: {scene}")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: give a new folder")
    layers, assets, unresolved = dependencies(scene)
    layer_of = {real(l.realPath): l for l in layers}
    files = sorted(set(layer_of) | {real(a) for a in assets})
    dest = destinations(str(scene), files)
    for src in files:
        target = out / dest[src]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
    for src, layer in layer_of.items():
        localise(layer, out / dest[src], out, dest)
    return {"layers": len(layer_of), "files": len(files) - len(layer_of), "kept": sorted(set(unresolved)),
            "bytes": sum(os.path.getsize(out / dest[f]) for f in files)}


def check(out: Path, scene_name: str, kept: list) -> list:
    """What is wrong with the export: a file it uses outside the folder, a path it cannot resolve, an absolute path left in a layer."""
    out = Path(real(out))
    layers, assets, unresolved = dependencies(out / scene_name)
    problems = [f"uses a file outside the export: {p}" for p in [real(l.realPath) for l in layers] + [real(a) for a in assets]
                if os.path.commonpath([str(out), p]) != str(out)]
    problems += [f"cannot resolve: {p}" for p in sorted(set(unresolved) - set(kept))]
    for layer in layers:
        absolute = []
        UsdUtils.ModifyAssetPaths(layer, lambda p: (absolute.append(p) if os.path.isabs(p) else None) or p)
        problems += [f"absolute path left in {Path(layer.realPath).name}: {p}" for p in sorted(set(absolute))]
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", type=Path, help="the scene.usd to export")
    ap.add_argument("out", type=Path, help="the folder to write (new or empty)")
    ap.add_argument("--zip", action="store_true", help="also write <out>.zip")
    args = ap.parse_args(argv)
    done = export(args.scene, args.out)
    problems = check(args.out, args.scene.name, done["kept"])
    print(f"{args.out}: {args.scene.name}, {done['layers'] - 1} referenced USD files and {done['files']} textures and shaders, "
          f"{done['bytes'] / 1e6:.0f} MB")
    if done["kept"]:
        print(f"left to Isaac Sim's own library: {', '.join(done['kept'])}")
    for p in problems:
        print(f"PROBLEM: {p}", file=sys.stderr)
    if problems:
        return 1
    if args.zip:
        out = Path(os.path.abspath(args.out))
        print(shutil.make_archive(str(out), "zip", root_dir=out.parent, base_dir=out.name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
