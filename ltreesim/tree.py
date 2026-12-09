"""The parametric axial tree of L-TreeSim and its file format ``ltree/2``.

A tree is a header and a flat list of organs. Lengths are in metres in the tree's own frame, which has its origin at
the trunk foot on the ground, z up and x along the row. Every organ is one record::

    {"id": 1, "type": "branch", "parent": 0, "at": 0.45, "pts": [[x, y, z], ...], "r": [r, ...],
     "born_at": 0.0, "removed_at": null}

The fields hold the parent, the attachment fraction ``at`` where ``pts[0]`` lies, the polyline ``pts`` with its
radii ``r``, and the birth and death times ``born_at`` and ``removed_at``. A removed organ keeps its record, so ids
stay stable. ``t`` is the phenological time (``STAGES``). A tree with a time is a formal tree. ``t: null`` marks an
unfinished one, which may hold organs not yet attached. ``ltreesim/docs/TREE_FORMAT.md`` is the reference.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

FORMAT = "ltree/2"
TREE_FILENAME = "tree.json"
#: The four key stages of a season, at t = 4 (season - 1) + index.
STAGES = ("dormant", "bud_break", "bloom", "harvest")
STEPS_PER_SEASON = 4
TYPES = ("trunk", "branch", "bud", "flower", "fruit")
WOODY = ("trunk", "branch")
RELATIONS = frozenset({("trunk", "branch"), ("trunk", "bud"), ("branch", "branch"), ("branch", "bud"),
                       ("bud", "branch"), ("bud", "flower"), ("flower", "fruit")})
FIELDS = ("id", "type", "parent", "at", "pts", "r", "born_at", "removed_at")
#: The per-organ physics overrides an organ may carry in ``phys`` (``tree_physics.MATERIALS`` has the wood's defaults,
#: ``fruits.FruitPhysics`` the fruit's).
PHYS_KEYS = ("density_kg_m3", "youngs_modulus_pa", "bend_limit_deg", "break_force_n", "break_hold_s",
             "snap_force_ratio", "stiffness_nm_per_rad", "damping_nm_s_per_rad")
#: A child's base must lie this close to its parent's polyline at ``at`` [m].
ATTACH_TOL_M = 0.002


class TreeError(ValueError):
    pass


def stage_of(t) -> str | None:
    """The stage name at formal time ``t`` (the key stage at or before it), or None for an unfinished tree."""
    if t is None:
        return None
    return STAGES[int(math.floor(float(t))) % STEPS_PER_SEASON]


def season_of(t) -> int | None:
    if t is None:
        return None
    return int(math.floor(float(t) / STEPS_PER_SEASON)) + 1


def is_key(t) -> bool:
    return t is not None and float(t) == math.floor(float(t))


# ------------------------------------------------------------------ geometry


def arc_length(pts) -> np.ndarray:
    """Cumulative arc length along a polyline (``s[0] == 0``)."""
    p = np.asarray(pts, dtype=float)
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])


def polyline_length(pts) -> float:
    return float(arc_length(pts)[-1])


def point_on(pts, at: float) -> np.ndarray:
    """The point at arc-length fraction ``at`` of a polyline."""
    p = np.asarray(pts, dtype=float)
    s = arc_length(p)
    if s[-1] <= 0.0:
        return p[0].copy()
    x = float(at) * float(s[-1])
    return np.array([np.interp(x, s, p[:, k]) for k in range(3)])


def value_on(values, pts, at: float) -> float:
    """A per-point quantity (a radius) interpolated at arc-length fraction ``at``."""
    s = arc_length(pts)
    if s[-1] <= 0.0:
        return float(values[0])
    return float(np.interp(float(at) * float(s[-1]), s, np.asarray(values, dtype=float)))


def fraction_at(pts, point) -> float:
    """The arc-length fraction of the polyline point nearest ``point`` (projected onto the spans)."""
    p = np.asarray(pts, dtype=float)
    q = np.asarray(point, dtype=float)
    a, b = p[:-1], p[1:]
    ab = b - a
    ab2 = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-18)
    u = np.clip(np.einsum("ij,ij->i", q[None, :] - a, ab) / ab2, 0.0, 1.0)
    d = np.linalg.norm(q[None, :] - (a + u[:, None] * ab), axis=1)
    k = int(np.argmin(d))
    s = arc_length(p)
    if s[-1] <= 0.0:
        return 0.0
    return float((s[k] + u[k] * (s[k + 1] - s[k])) / s[-1])


# --------------------------------------------------------------------- tree


class Tree:
    """The organs of one tree at one timestep, indexed for the queries (parent, children, ancestors, subtree)."""

    def __init__(self, t: float | None = None, key: bool | None = None, physics: dict | None = None,
                 derived_from: list | None = None, day: float | None = None, ledger: dict | None = None):
        self.t = None if t is None else float(t)
        self.key = bool(is_key(self.t) and derived_from is None) if key is None else bool(key)
        self.derived_from = list(derived_from) if derived_from is not None else None
        self.day = None if day is None else float(day)
        self.ledger = dict(ledger) if ledger else None
        self.physics = dict(physics) if physics else None
        self.organs: dict = {}        # id -> record, exactly the file's fields
        self._children: dict = {}     # id -> [child ids], kept sorted
        self.dropped: list = []       # (record, reason) a non-strict load left out

    # ------------------------------------------------------------ records

    def __len__(self) -> int:
        return len(self.organs)

    def __iter__(self):
        return iter(sorted(self.organs.values(), key=lambda o: o["id"]))

    def __contains__(self, oid) -> bool:
        return oid in self.organs

    def __getitem__(self, oid) -> dict:
        return self.organs[oid]

    def ids(self) -> list:
        return sorted(self.organs)

    @property
    def stage_name(self) -> str | None:
        return stage_of(self.t)

    @property
    def season(self) -> int | None:
        return season_of(self.t)

    def _on(self, rec: dict, t=None) -> bool:
        """Whether a record is on the tree at time ``t`` (the tree's own time by default): not yet removed and, in a
        formal tree, already born."""
        t = self.t if t is None else t
        rem, born = rec["removed_at"], rec["born_at"]
        if t is None:
            return rem is None
        return (rem is None or rem > t) and (born is None or born <= t)

    def of_type(self, *types, present: bool = True) -> list:
        """Ids of the organs of these types in id order, present ones only by default."""
        return [o["id"] for o in self if o["type"] in types and (not present or self._on(o))]

    def woody(self, present: bool = True) -> list:
        return self.of_type(*WOODY, present=present)

    def present(self, oid, t: float | None = None) -> bool:
        """Whether the organ is on the tree at time ``t`` (the tree's own time by default)."""
        return self._on(self.organs[oid], t)

    def next_id(self) -> int:
        return max(self.organs) + 1 if self.organs else 0

    # ------------------------------------------------------------ queries

    def parent(self, oid) -> int | None:
        return self.organs[oid]["parent"]

    def children(self, oid, present: bool = True) -> list:
        kids = self._children.get(oid, [])
        return [c for c in kids if self._on(self.organs[c])] if present else list(kids)

    def ancestors(self, oid) -> list:
        """The path to the trunk: parent, grandparent and so on, ending with the trunk. An unattached organ's path ends
        early."""
        out, seen = [], {oid}
        p = self.organs[oid]["parent"]
        while p is not None and p in self.organs and p not in seen:
            out.append(p)
            seen.add(p)
            p = self.organs[p]["parent"]
        return out

    def subtree(self, oid, present: bool = True) -> list:
        """The organ and everything it bears, pre-order."""
        out, stack = [], [oid]
        while stack:
            k = stack.pop()
            out.append(k)
            stack.extend(reversed(self.children(k, present)))
        return out

    def level(self, oid) -> int:
        """Branch level, the number of woody ancestors: 0 for the trunk, 1 for a primary branch, and so on."""
        return sum(1 for a in self.ancestors(oid) if self.organs[a]["type"] in WOODY)

    def root(self) -> int | None:
        """The trunk's id (0 in a valid tree)."""
        for o in self:
            if o["type"] == "trunk":
                return o["id"]
        return None

    def unattached(self) -> list:
        """Organs other than the trunk with no parent (fragments of an intermediate tree)."""
        return [o["id"] for o in self if o["parent"] is None and o["type"] != "trunk"]

    # ----------------------------------------------------------- geometry

    def pts(self, oid) -> np.ndarray:
        return np.asarray(self.organs[oid]["pts"], dtype=float)

    def r(self, oid) -> np.ndarray:
        return np.asarray(self.organs[oid]["r"], dtype=float)

    def base(self, oid) -> np.ndarray:
        return self.pts(oid)[0]

    def tip(self, oid) -> np.ndarray:
        return self.pts(oid)[-1]

    def direction(self, oid) -> np.ndarray:
        p = self.pts(oid)
        d = p[1] - p[0]
        n = np.linalg.norm(d)
        return d / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])

    def length(self, oid) -> float:
        return polyline_length(self.organs[oid]["pts"])

    def point_at(self, oid, at: float) -> np.ndarray:
        return point_on(self.organs[oid]["pts"], at)

    def radius_at(self, oid, at: float) -> float:
        return value_on(self.organs[oid]["r"], self.organs[oid]["pts"], at)

    def attach_point(self, oid) -> np.ndarray | None:
        """Where the organ's base should be: its parent's polyline at ``at`` (None when unattached)."""
        o = self.organs[oid]
        if o["parent"] is None or o["at"] is None or o["parent"] not in self.organs:
            return None
        return self.point_at(o["parent"], o["at"])

    def attach_error(self, oid) -> float:
        p = self.attach_point(oid)
        return 0.0 if p is None else float(np.linalg.norm(self.base(oid) - p))

    # ----------------------------------------------------------- mutation

    def add(self, type: str, parent: int | None, at: float | None, pts, r, born_at: float | None = None,
            removed_at: float | None = None, oid: int | None = None, snap: bool = False, phys: dict | None = None) -> int:
        """Add one organ and return its id (the next free one unless ``oid`` is given).

        ``snap`` translates the polyline so its base lands on the parent at ``at`` (what generators want). Without it
        the base must already be within ``ATTACH_TOL_M``. ``parent=None`` on a non-trunk organ is only allowed while
        the tree is unfinished (``t`` is None). ``born_at`` defaults to the tree's ``t``.
        """
        if type not in TYPES:
            raise TreeError(f"unknown organ type {type!r}")
        pts = [[float(c) for c in p] for p in np.asarray(pts, dtype=float).reshape(-1, 3)]
        r = [float(v) for v in np.asarray(r, dtype=float).reshape(-1)]
        if len(pts) < 2 or len(r) != len(pts):
            raise TreeError(f"{type}: a polyline needs >= 2 points and one radius per point ({len(pts)}, {len(r)})")
        if oid is None:
            oid = self.next_id()
        if oid in self.organs:
            raise TreeError(f"organ {oid} exists")
        if type == "trunk":
            if self.root() is not None:
                raise TreeError("the tree has a trunk already")
            if parent is not None or oid != 0:
                raise TreeError("the trunk is organ 0 and has no parent")
            at = None
        elif parent is None:
            if self.t is not None:
                raise TreeError(f"{type} {oid}: an organ of a formal tree needs a parent")
            at = None
        else:
            if parent not in self.organs:
                raise TreeError(f"{type} {oid}: parent {parent} does not exist")
            rel = (self.organs[parent]["type"], type)
            if rel not in RELATIONS:
                raise TreeError(f"{type} {oid}: a {rel[0]} cannot bear a {type}")
            if at is None or not (0.0 <= float(at) <= 1.0):
                raise TreeError(f"{type} {oid}: at must lie in [0, 1], got {at!r}")
            at = float(at)
            target = self.point_at(parent, at)
            if snap:
                shift = target - np.asarray(pts[0])
                pts = [[float(c) for c in (np.asarray(p) + shift)] for p in pts]
            elif float(np.linalg.norm(target - np.asarray(pts[0]))) > ATTACH_TOL_M:
                raise TreeError(f"{type} {oid}: base is {np.linalg.norm(target - np.asarray(pts[0])):.4f} m "
                                f"from parent {parent} at {at:.3f}")
        if born_at is None:
            born_at = self.t
        rec = {"id": int(oid), "type": type, "parent": None if parent is None else int(parent), "at": at,
               "pts": pts, "r": r, "born_at": None if born_at is None else float(born_at),
               "removed_at": None if removed_at is None else float(removed_at)}
        if phys:
            rec["phys"] = dict(phys)
        self._insert(rec)
        return int(oid)

    def _insert(self, rec: dict) -> None:
        self.organs[rec["id"]] = rec
        self._children.setdefault(rec["id"], [])
        if rec["parent"] is not None:
            kids = self._children.setdefault(rec["parent"], [])
            kids.append(rec["id"])
            kids.sort()

    def attach(self, oid, parent: int, at: float, prefix_pts=(), prefix_r=()) -> None:
        """Give an unattached organ its parent. ``prefix_pts``/``prefix_r`` (a bridge from the parent to the organ's
        first point, excluding it) are prepended so the new base lies on the parent at ``at``."""
        o = self.organs[oid]
        if o["parent"] is not None:
            raise TreeError(f"organ {oid} is attached already")
        if parent not in self.organs or (self.organs[parent]["type"], o["type"]) not in RELATIONS:
            raise TreeError(f"organ {oid}: cannot attach a {o['type']} to {parent}")
        if parent in self.subtree(oid, present=False):
            raise TreeError(f"organ {oid}: attaching to {parent} would make a cycle")
        pts = [[float(c) for c in p] for p in np.asarray(prefix_pts, dtype=float).reshape(-1, 3)] + o["pts"]
        r = [float(v) for v in np.asarray(prefix_r, dtype=float).reshape(-1)] + o["r"]
        if len(r) != len(pts):
            raise TreeError(f"organ {oid}: bridge radii do not match its points")
        at = float(at)
        err = float(np.linalg.norm(self.point_at(parent, at) - np.asarray(pts[0])))
        if err > ATTACH_TOL_M:
            raise TreeError(f"organ {oid}: base is {err:.4f} m from parent {parent} at {at:.3f}")
        L_old, L_new = polyline_length(o["pts"]), polyline_length(pts)
        o.update({"parent": int(parent), "at": at, "pts": pts, "r": r})
        if L_new > 0:  # what hung on the organ keeps its place: its fractions move past the bridge
            for c in self._children.get(oid, []):
                self.organs[c]["at"] = float(min(1.0, max(0.0, (L_new - L_old + float(self.organs[c]["at"]) * L_old) / L_new)))
        kids = self._children.setdefault(parent, [])
        kids.append(oid)
        kids.sort()

    def reverse(self, oid) -> None:
        """Turn an unattached organ's polyline around, so its tip becomes the base. What hangs on it keeps its place."""
        o = self.organs[oid]
        if o["parent"] is not None:
            raise TreeError(f"organ {oid}: only an unattached organ can be reversed")
        for c in self._children.get(oid, []):
            self.organs[c]["at"] = 1.0 - float(self.organs[c]["at"])
        o["pts"], o["r"] = o["pts"][::-1], o["r"][::-1]

    def set_geometry(self, oid, pts=None, r=None) -> None:
        """Replace an organ's polyline and/or radii (an intermediate-tree edit: refinement, rescaled radii).

        The base may not move away from the parent. Children's bases are re-snapped onto the new polyline."""
        o = self.organs[oid]
        if pts is not None:
            pts = [[float(c) for c in p] for p in np.asarray(pts, dtype=float).reshape(-1, 3)]
        else:
            pts = o["pts"]
        r = [float(v) for v in np.asarray(r, dtype=float).reshape(-1)] if r is not None else o["r"]
        if len(pts) < 2 or len(r) != len(pts):
            raise TreeError(f"organ {oid}: polyline needs >= 2 points and one radius per point")
        o["pts"], o["r"] = pts, r
        for c in self._children.get(oid, []):
            child = self.organs[c]
            target = self.point_at(oid, child["at"])
            shift = target - np.asarray(child["pts"][0])
            if np.linalg.norm(shift) > 0:
                self.set_geometry(c, [np.asarray(p) + shift for p in child["pts"]], None)

    def grow(self, oid, pts, r) -> None:
        """Growth between key timesteps: the organ may only elongate (at the tip) and thicken.

        The old polyline stays as the prefix of the new one, point for point. What hangs on it keeps its place: the
        children's ``at`` is rescaled by the old over the new length. No radius shrinks where the old polyline ran."""
        o = self.organs[oid]
        new_pts = np.asarray(pts, dtype=float).reshape(-1, 3)
        new_r = np.asarray(r, dtype=float).reshape(-1)
        old_pts, old_r = self.pts(oid), self.r(oid)
        n = len(old_pts)
        if len(new_pts) < n or np.abs(new_pts[:n] - old_pts).max() > 1e-9:
            raise TreeError(f"organ {oid}: growth keeps the old polyline and appends beyond its tip")
        if len(new_r) != len(new_pts) or np.any(new_r[:n] + 1e-9 < old_r):
            raise TreeError(f"organ {oid}: growth may not thin the organ")
        L_old, L_new = polyline_length(old_pts), polyline_length(new_pts)
        o["pts"] = [[float(c) for c in p] for p in new_pts]
        o["r"] = [float(v) for v in new_r]
        if L_new > L_old > 0:
            for c in self._children.get(oid, []):
                self.organs[c]["at"] = float(self.organs[c]["at"]) * L_old / L_new

    def prune(self, oid, t: float) -> list:
        """Cut the organ at time ``t``: it and every descendant on the tree then get ``removed_at = t``. Returns
        the ids removed. A cut at a fractional t between two key trees is recorded in the next key tree."""
        if t is None:
            raise TreeError("prune needs the time of the cut")
        removed = []
        stack = [oid]
        while stack:
            k = stack.pop()
            rec = self.organs[k]
            if rec["removed_at"] is not None and rec["removed_at"] <= float(t):
                continue
            if rec["born_at"] is not None and rec["born_at"] > float(t):
                continue
            rec["removed_at"] = float(t)
            removed.append(k)
            stack.extend(reversed(self._children.get(k, [])))
        return removed

    # --------------------------------------------------------- validation

    def validate(self, finalized: bool | None = None) -> list:
        """The problems with this tree (an empty list means it is valid). ``finalized`` (the strict, formal-tree
        rules) defaults to ``t`` being set.

        These are invariants 1 (one root, the trunk), 2 (every organ reaches the trunk, no cycles), 3 (allowed
        relations) and 4 (bases on parents) of the format. The fifth, id stability, is ``check_ids`` between two trees.
        """
        if finalized is None:
            finalized = self.t is not None
        problems = []
        if self.t is not None:
            if self.key and not is_key(self.t):
                problems.append(f"a key tree sits at an integer t, not {self.t}")
            if self.derived_from is not None and (len(self.derived_from) != 2 or not self.derived_from[0] <= self.t <= self.derived_from[1]):
                problems.append(f"derived_from {self.derived_from} does not bracket t = {self.t}")
        roots = [o["id"] for o in self if o["type"] == "trunk"]
        if len(roots) != 1:
            problems.append(f"invariant 1: {len(roots)} trunks")
        elif roots[0] != 0 or self.organs[0]["parent"] is not None:
            problems.append("invariant 1: the trunk must be organ 0 with no parent")
        for o in self:
            k = o["id"]
            p = o["parent"]
            if o["type"] != "trunk" and p is None:
                if finalized:
                    problems.append(f"invariant 2: {o['type']} {k} is not attached")
                continue
            if o["type"] == "trunk":
                continue
            if p not in self.organs:
                problems.append(f"invariant 2: {o['type']} {k} hangs on missing organ {p}")
                continue
            anc = self.ancestors(k)
            top = self.organs[anc[-1]] if anc else None
            if top is None or (top["type"] != "trunk" and (finalized or top["parent"] is not None)):
                problems.append(f"invariant 2: {o['type']} {k} does not reach the trunk")
            if k in anc:
                problems.append(f"invariant 2: {o['type']} {k} is its own ancestor")
            rel = (self.organs[p]["type"], o["type"])
            if rel not in RELATIONS:
                problems.append(f"invariant 3: {rel[0]} {p} bears {o['type']} {k}")
            if o["at"] is None or not (0.0 <= o["at"] <= 1.0):
                problems.append(f"invariant 4: {o['type']} {k} has at={o['at']!r}")
            else:
                err = self.attach_error(k)
                if err > ATTACH_TOL_M:
                    problems.append(f"invariant 4: {o['type']} {k} base is {err * 1e3:.1f} mm off parent {p}")
            par = self.organs[p]
            if par["removed_at"] is not None and (o["removed_at"] is None or o["removed_at"] > par["removed_at"]):
                problems.append(f"{o['type']} {k} outlives its removed parent {p}")
            if o["born_at"] is not None and par["born_at"] is not None and o["born_at"] < par["born_at"]:
                problems.append(f"{o['type']} {k} is older than its parent {p}")
            if finalized and o["born_at"] is None:
                problems.append(f"{o['type']} {k} has no born_at")
            if self.t is not None and o["born_at"] is not None and o["born_at"] > self.t:
                problems.append(f"{o['type']} {k} is born after the tree's time")
            if o["removed_at"] is not None and o["born_at"] is not None and o["removed_at"] < o["born_at"]:
                problems.append(f"{o['type']} {k} is removed before it is born")
        return problems

    # ------------------------------------------------------------ files

    def to_dict(self) -> dict:
        d = {"format": FORMAT, "t": self.t, "key": bool(self.key), "season": self.season, "stage_name": self.stage_name}
        if self.derived_from is not None:
            d["derived_from"] = list(self.derived_from)
        if self.day is not None:
            d["day"] = self.day
        if self.ledger:
            d["ledger"] = dict(self.ledger)
        if self.physics:
            d["physics"] = dict(self.physics)
        d["organs"] = [_canonical(o) for o in self]
        return d

    def dumps(self) -> str:
        """One organ per line, so a diff between timesteps reads organ by organ."""
        d = self.to_dict()
        head = {k: v for k, v in d.items() if k != "organs"}
        lines = [json.dumps(head)[:-1] + ', "organs": [']
        body = [" " + json.dumps(o, separators=(",", ":")) for o in d["organs"]]
        return "\n".join(lines + [",\n".join(body)] + ["]}"]) + "\n"

    def save(self, path) -> Path:
        path = Path(path)
        path.write_text(self.dumps())
        return path

    @classmethod
    def from_dict(cls, d: dict, strict: bool = True) -> "Tree":
        """A tree from its dict. ``strict`` raises on the first malformed organ. Otherwise malformed organs and
        everything that hung on them are dropped into ``tree.dropped`` and the rest is kept."""
        if not isinstance(d, dict) or d.get("format") != FORMAT:
            raise TreeError(f"not an {FORMAT} tree (format={d.get('format') if isinstance(d, dict) else None!r})")
        t = d.get("t")
        if t is not None and (not isinstance(t, (int, float)) or isinstance(t, bool) or not math.isfinite(t)):
            raise TreeError(f"t must be a number or null, got {t!r}")
        key = d.get("key")
        if key is not None and not isinstance(key, bool):
            raise TreeError(f"key must be true or false, got {key!r}")
        tree = cls(t=t, key=key, physics=d.get("physics") or None, derived_from=d.get("derived_from"),
                   day=d.get("day"), ledger=d.get("ledger") or None)
        records = d.get("organs")
        if not isinstance(records, list):
            raise TreeError("organs must be a list")
        pending = []
        for rec in records:
            problem = _record_problem(rec, t)
            if problem:
                if strict:
                    raise TreeError(problem)
                tree.dropped.append((rec, problem))
                continue
            pending.append(_canonical(rec))
        # Parents before children, so attachment can be checked as records land.
        pending.sort(key=lambda o: o["id"])
        placed = {}
        progress = True
        while pending and progress:
            progress, rest = False, []
            for rec in pending:
                p = rec["parent"]
                if p is not None and p not in placed:
                    rest.append(rec)
                    continue
                problem = _placement_problem(tree, rec, t)
                if problem:
                    if strict:
                        raise TreeError(problem)
                    tree.dropped.append((rec, problem))
                else:
                    tree._insert(rec)
                    placed[rec["id"]] = True
                progress = True
            pending = rest
        for rec in pending:  # parents never arrived (missing, dropped or cyclic)
            problem = f"{rec['type']} {rec['id']}: parent {rec['parent']} is missing"
            if strict:
                raise TreeError(problem)
            tree.dropped.append((rec, problem))
        return tree

    @classmethod
    def load(cls, path, strict: bool = True) -> "Tree":
        with open(path) as f:
            return cls.from_dict(json.load(f), strict=strict)

    def copy(self) -> "Tree":
        return Tree.from_dict(json.loads(json.dumps(self.to_dict())))


def _canonical(rec: dict) -> dict:
    out = {k: rec[k] for k in FIELDS}
    if rec.get("phys"):
        out["phys"] = rec["phys"]
    return out


def _record_problem(rec, t) -> str | None:
    """Why a raw record cannot be an organ (field-level checks only)."""
    if not isinstance(rec, dict):
        return f"organ record is not an object: {rec!r}"
    missing = [k for k in FIELDS if k not in rec]
    if missing:
        return f"organ {rec.get('id')!r} lacks {missing}"
    k = rec["id"]
    if not isinstance(k, int) or isinstance(k, bool) or k < 0:
        return f"organ id {k!r} is not a non-negative integer"
    if rec["type"] not in TYPES:
        return f"organ {k}: unknown type {rec['type']!r}"
    p = rec["parent"]
    if p is not None and (not isinstance(p, int) or isinstance(p, bool)):
        return f"organ {k}: parent {p!r} is not an id"
    at = rec["at"]
    if at is not None and (not isinstance(at, (int, float)) or isinstance(at, bool) or not 0.0 <= at <= 1.0):
        return f"organ {k}: at={at!r} is not a fraction"
    pts, r = rec["pts"], rec["r"]
    if (not isinstance(pts, list) or len(pts) < 2 or not isinstance(r, list) or len(r) != len(pts)
            or any(not isinstance(p3, list) or len(p3) != 3 for p3 in pts)):
        return f"organ {k}: pts/r malformed"
    try:
        arr = np.asarray(pts, dtype=float)
        rad = np.asarray(r, dtype=float)
    except (TypeError, ValueError):
        return f"organ {k}: pts/r are not numbers"
    if not np.all(np.isfinite(arr)) or not np.all(np.isfinite(rad)) or np.any(rad < 0):
        return f"organ {k}: pts/r are not finite non-negative numbers"
    for key in ("born_at", "removed_at"):
        v = rec[key]
        if v is not None and (not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v)):
            return f"organ {k}: {key}={v!r} is not a time"
    if t is not None and rec["born_at"] is None:
        return f"organ {k}: no born_at in a formal tree"
    if rec["removed_at"] is not None and rec["born_at"] is not None and rec["removed_at"] < rec["born_at"]:
        return f"organ {k}: removed before born"
    phys = rec.get("phys")
    if phys is not None:
        if not isinstance(phys, dict) or any(key not in PHYS_KEYS for key in phys):
            return f"organ {k}: phys keys must be among {PHYS_KEYS}"
    return None


def _placement_problem(tree: Tree, rec: dict, t) -> str | None:
    """Why a well-formed record cannot be placed in ``tree`` (its parent is already in)."""
    k, p = rec["id"], rec["parent"]
    if k in tree.organs:
        return f"organ {k}: duplicate id"
    if rec["type"] == "trunk":
        if p is not None or k != 0:
            return "the trunk must be organ 0 with no parent"
        if tree.root() is not None:
            return f"organ {k}: a second trunk"
        return None
    if p is None:
        return f"{rec['type']} {k}: not attached" if t is not None else None
    if p == k:
        return f"organ {k}: is its own parent"
    par = tree.organs[p]
    if (par["type"], rec["type"]) not in RELATIONS:
        return f"invariant 3: {par['type']} {p} cannot bear {rec['type']} {k}"
    if rec["at"] is None:
        return f"invariant 4: {rec['type']} {k} has no at"
    err = float(np.linalg.norm(point_on(par["pts"], rec["at"]) - np.asarray(rec["pts"][0], dtype=float)))
    if err > ATTACH_TOL_M:
        return f"invariant 4: {rec['type']} {k} base is {err * 1e3:.1f} mm off parent {p}"
    return None


# ------------------------------------------------------------- between steps


def check_ids(before: Tree, after: Tree) -> list:
    """Invariant 5 between two key trees. Every id present in both keeps its type, parent, base point and
    ``born_at`` (``at`` may be rescaled when the parent elongates). The organs of ``before`` are all still recorded,
    new organs are born inside the interval, and no new organ hangs on an organ that was already removed."""
    problems = []
    for o in before:
        k = o["id"]
        if k not in after:
            problems.append(f"organ {k} vanished (removed organs keep their record)")
            continue
        n = after[k]
        for key in ("type", "parent", "born_at"):
            if n[key] != o[key]:
                problems.append(f"organ {k}: {key} changed {o[key]!r} -> {n[key]!r}")
        if np.linalg.norm(np.asarray(n["pts"][0]) - np.asarray(o["pts"][0])) > 1e-6:
            problems.append(f"organ {k}: base moved")
        if o["removed_at"] is not None and n["removed_at"] != o["removed_at"]:
            problems.append(f"organ {k}: removed_at changed {o['removed_at']!r} -> {n['removed_at']!r}")
    for o in after:
        k = o["id"]
        if k not in before:
            if after.t is not None and before.t is not None and not (before.t < o["born_at"] <= after.t):
                problems.append(f"new organ {k} has born_at {o['born_at']!r}, expected in ({before.t}, {after.t}]")
            p = o["parent"]
            if p is not None and p in before and before[p]["removed_at"] is not None:
                problems.append(f"new organ {k} hangs on organ {p}, removed at {before[p]['removed_at']}")
    return problems


def events(before: Tree, after: Tree) -> list:
    """What changed from ``before`` to ``after``, each event as ``{"event", "id", "type", ...}``. The events are
    ``grow`` (longer or thicker), ``add`` (new organ) and ``prune`` (removed in this step)."""
    out = []
    for o in after:
        k = o["id"]
        if k not in before:
            out.append({"event": "add", "id": k, "type": o["type"], "parent": o["parent"], "at": o["at"], "t": o["born_at"]})
            if o["removed_at"] is not None:   # born and thinned within the step
                out.append({"event": "prune", "id": k, "type": o["type"], "t": o["removed_at"]})
            continue
        b = before[k]
        if o["removed_at"] is not None and b["removed_at"] is None:
            out.append({"event": "prune", "id": k, "type": o["type"], "t": o["removed_at"]})
            continue
        dl = polyline_length(o["pts"]) - polyline_length(b["pts"])
        dr = float(np.max(np.asarray(o["r"])) - np.max(np.asarray(b["r"])))
        if dl > 1e-6 or dr > 1e-6 or o["pts"] != b["pts"] or o["r"] != b["r"]:
            out.append({"event": "grow", "id": k, "type": o["type"], "length_m": round(dl, 4), "radius_m": round(dr, 5)})
    return out


def bridged(before: Tree, after: Tree) -> dict:
    """Organs unattached in ``before`` and attached in ``after``: ``{id: bridge length [m]}`` (the prefix added)."""
    out = {}
    for k in before.unattached():
        if k in after and after[k]["parent"] is not None:
            out[k] = max(0.0, polyline_length(after[k]["pts"]) - polyline_length(before[k]["pts"]))
    return out


# ------------------------------------------------------------ module functions


def validate(tree: Tree, finalized: bool | None = None):
    return tree.validate(finalized)


def summary(tree: Tree) -> dict:
    """Counts for logs and cache stamps (not part of the tree)."""
    counts = {}
    for o in tree:
        if tree._on(o):
            counts[o["type"]] = counts.get(o["type"], 0) + 1
    woody = tree.woody()
    top = max((float(np.max(tree.pts(k)[:, 2])) for k in woody), default=0.0)
    return {"t": tree.t, "key": tree.key, "season": tree.season, "stage_name": tree.stage_name, "organs": len(tree), "present": counts,
            "max_level": max((tree.level(k) for k in woody), default=0), "top_m": top,
            "unattached": len(tree.unattached()),
            "trunk_base_radius_m": float(tree.r(0)[0]) if 0 in tree else math.nan}
