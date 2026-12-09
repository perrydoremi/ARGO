"""Links of the physics model: how the woody organs are cut into rigid capsule segments.

The tree (``ltreesim.tree``) is the state. The links are derived from it at build time like a mesh and are never
stored. ``segment_tree`` cuts every present trunk and branch organ into ``Segment``s of equal arc length. Their number
follows the rules per branch level in ``SegmentationConfig``. ``segment_tree_budgeted`` coarsens until the whole tree
fits the link budget (PhysX CPU articulations fail above ~250 links). Non-woody organs (buds, flowers, fruits) ride on
the link of the branch bearing them (``organ_link``). The module needs only the standard library and numpy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .tree import WOODY, Tree, arc_length

#: Arc-interpolated radius samples kept per link. The number is odd so that
#: index ``RADIUS_SAMPLES // 2`` is the link midpoint and each half-link has an
#: integer number of trapezoid intervals. ``tree_physics`` integrates the
#: bending compliance and the frustum mass over them.
RADIUS_SAMPLES = 9


# ------------------------------------------------------------ segmentation


#: Lowest ``min_segs`` that ``coarsened`` may reach: 2 links for level 1, 1 link for deeper levels.
_MIN_SEGS_FLOOR = {1: 2, 2: 1}


@dataclass
class SegmentationConfig:
    """How finely centerlines are cut into rigid links: a maximum link length and a link count range per level.

    Level 0 (trunk) and level 1 (primaries) have their own rules. Deeper levels use ``level_rules``, which is
    ``{level: (max_len, min_segs, max_segs)}``. The highest key not above the level applies, and the level-1 rule is
    the fallback. Twigs are short, and with the half-link stiffness a 2-link chain is already within 25 % of the
    beam. Deeper levels therefore default to coarser rules than the primaries that carry the sway.

    ``max_links`` caps the links of one tree: ``segment_tree_budgeted`` coarsens levels >= 1 until the tree fits.
    PhysX (CPU) crashes above ~250 links in a single articulation, and fewer links are cheaper.
    """

    trunk_max_link_len_m: float = 0.30
    trunk_min_links: int = 8
    trunk_max_links: int = 12
    branch_max_link_len_m: float = 0.15
    branch_min_links: int = 3
    branch_max_links: int = 8
    level_rules: dict = field(default_factory=lambda: {2: (0.20, 2, 5), 3: (0.25, 1, 3)})
    max_links: int | None = 240

    def _rules(self) -> dict:
        # JSON round-trips turn keys into strings and tuples into lists.
        return {int(k): (float(v[0]), int(v[1]), int(v[2]))
                for k, v in (self.level_rules or {}).items()}

    def limits(self, level: int) -> tuple[float, int, int]:
        if level == 0:
            return self.trunk_max_link_len_m, self.trunk_min_links, self.trunk_max_links
        rules = self._rules()
        keys = [k for k in rules if 2 <= k <= level]
        if level >= 2 and keys:
            return rules[max(keys)]
        return self.branch_max_link_len_m, self.branch_min_links, self.branch_max_links

    def coarsened(self, factor: float = 1.25) -> "SegmentationConfig":
        """A copy with every level >= 1 cut more coarsely (trunk unchanged).

        Segment lengths grow by ``factor`` and ``max_segs`` drops by one. Once
        ``max_segs`` sits on ``min_segs`` the minimum itself is lowered, down
        to 2 links for primaries and 1 link for deeper levels.
        """
        def coarse(rule, floor):
            max_len, min_segs, max_segs = rule
            if max_segs <= min_segs:
                min_segs = max(floor, min_segs - 1)
            return max_len * factor, min_segs, max(min_segs, max_segs - 1)

        b_len, b_min, b_max = coarse(
            (self.branch_max_link_len_m, self.branch_min_links, self.branch_max_links), _MIN_SEGS_FLOOR[1])
        rules = {k: coarse(v, _MIN_SEGS_FLOOR[2]) for k, v in self._rules().items()}
        return SegmentationConfig(
            trunk_max_link_len_m=self.trunk_max_link_len_m, trunk_min_links=self.trunk_min_links,
            trunk_max_links=self.trunk_max_links, branch_max_link_len_m=b_len, branch_min_links=b_min,
            branch_max_links=b_max, level_rules=rules, max_links=self.max_links)


@dataclass
class Segmentation:
    """Result of ``segment_tree_budgeted``: the links and the rules that produced them."""

    segments: list
    config: SegmentationConfig
    attempts: int = 0           # coarsening rounds applied
    budget_met: bool = True
    folded: list = field(default_factory=list)   # woody organs given no link of their own (they ride on their bearer's)


@dataclass
class Segment:
    """One rigid link: a straight capsule from ``p0`` to ``p1``."""

    id: int
    organ_id: int
    level: int
    parent_segment: int | None
    p0: np.ndarray
    p1: np.ndarray
    radius: float
    #: Arc-length parameter range on the source branch covered by this segment.
    s0: float = 0.0
    s1: float = 0.0
    children: list = field(default_factory=list)
    #: ``RADIUS_SAMPLES`` radii sampled uniformly from ``p0`` to ``p1`` along the
    #: source centerline (tapered). ``radius`` is their mean. Hand-built
    #: segments without a profile get a constant one.
    radius_profile: np.ndarray | None = None

    def __post_init__(self):
        if self.radius_profile is None:
            self.radius_profile = np.full(RADIUS_SAMPLES, float(self.radius))
        else:
            self.radius_profile = np.asarray(self.radius_profile, dtype=float)

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.p1 - self.p0))

    @property
    def direction(self) -> np.ndarray:
        d = self.p1 - self.p0
        n = np.linalg.norm(d)
        return d / n if n > 0 else np.array([0.0, 0.0, 1.0])

    @property
    def midpoint(self) -> np.ndarray:
        return 0.5 * (self.p0 + self.p1)

    @property
    def is_tip(self) -> bool:
        return not self.children


def radius_profiles(points, radii, breaks, samples: int = RADIUS_SAMPLES) -> np.ndarray:
    """Arc-interpolated radius at ``samples`` uniform stations of every span.

    ``breaks[n+1]`` are arc-length cut points on the centerline. Returns
    ``profiles[n, samples]`` with ``profiles[i, 0]`` at ``breaks[i]`` and
    ``profiles[i, -1]`` at ``breaks[i+1]``.
    """
    pts = np.asarray(points, dtype=float)
    rad = np.asarray(radii, dtype=float)
    s = arc_length(pts)
    breaks = np.asarray(breaks, dtype=float)
    n = len(breaks) - 1
    u = np.linspace(0.0, 1.0, samples)
    stations = breaks[:-1, None] + (breaks[1:] - breaks[:-1])[:, None] * u[None, :]
    return np.interp(stations.reshape(-1), s, rad).reshape(n, samples)


def resample_branch(points, radii, max_len: float, min_segs: int, max_segs: int):
    """Cut a centerline into ``n`` straight segments of equal arc length.

    ``n = clip(ceil(L / max_len), min_segs, max_segs)``. Returns
    ``(endpoints[n+1, 3], seg_radii[n], s_breaks[n+1])``. Each segment's radius
    is the mean of its ``radius_profiles`` samples over the span.
    """
    pts = np.asarray(points, dtype=float)
    s = arc_length(pts)
    total = float(s[-1])
    if total <= 0.0:
        raise ValueError("degenerate branch (zero length)")
    n = int(min(max(math.ceil(total / max_len), min_segs), max_segs))
    breaks = np.linspace(0.0, total, n + 1)
    endpoints = np.stack([np.interp(breaks, s, pts[:, k]) for k in range(3)], axis=1)
    seg_radii = radius_profiles(pts, radii, breaks).mean(axis=1)
    return endpoints, seg_radii, breaks


def segment_tree(tree: Tree, cfg: SegmentationConfig | None = None, folded=()) -> list[Segment]:
    """Segment every present woody organ of a tree into connected rigid links.

    The first segment of a branch is parented to the segment of its bearer whose arc-length span contains the
    attachment point ``at``. A branch born from a bud hangs on the bud's branch (a bud has no link of its own).
    Organs in ``folded`` get no link either. What hangs on them rides on the link of their own bearer, at their base.
    ``segment_tree_budgeted`` folds the shortest shoots when coarsening alone cannot meet the link budget.
    """
    cfg = cfg or SegmentationConfig()
    folded = frozenset(int(k) for k in folded)
    segments: list[Segment] = []
    per_organ: dict[int, tuple[list[int], np.ndarray]] = {}
    for oid in bearers_first(tree):
        if oid in folded:
            continue
        level = tree.level(oid)
        max_len, min_segs, max_segs = cfg.limits(level)
        pts, rad = tree.pts(oid), tree.r(oid)
        endpoints, seg_radii, breaks = resample_branch(pts, rad, max_len, min_segs, max_segs)
        profiles = radius_profiles(pts, rad, breaks)
        parent_seg = None
        bearer, s_attach = woody_bearer(tree, oid, folded)
        if bearer is not None:
            parent_ids, parent_breaks = per_organ[bearer]
            k = int(np.searchsorted(parent_breaks, s_attach, side="right") - 1)
            k = min(max(k, 0), len(parent_ids) - 1)
            parent_seg = parent_ids[k]
        ids = []
        for i in range(len(seg_radii)):
            seg = Segment(id=len(segments), organ_id=int(oid), level=level, parent_segment=parent_seg,
                          p0=endpoints[i].copy(), p1=endpoints[i + 1].copy(), radius=float(seg_radii[i]),
                          s0=float(breaks[i]), s1=float(breaks[i + 1]), radius_profile=profiles[i])
            segments.append(seg)
            if parent_seg is not None:
                segments[parent_seg].children.append(seg.id)
            ids.append(seg.id)
            parent_seg = seg.id
        per_organ[int(oid)] = (ids, breaks)
    return segments


def bearers_first(tree: Tree) -> list:
    """The present woody organs ordered so that every organ comes after the woody organ it hangs on. Ids need not be
    in that order, because a measured branch can be re-attached onto a later organ."""
    woody = tree.woody()
    bearer = {oid: woody_bearer(tree, oid)[0] for oid in woody}
    order, done, remaining = [], set(), list(woody)
    while remaining:
        ready = [oid for oid in remaining if bearer[oid] is None or bearer[oid] in done]
        if not ready:
            raise ValueError(f"woody organs hang on each other in a cycle: {sorted(remaining)[:5]}")
        order += ready
        done.update(ready)
        remaining = [oid for oid in remaining if oid not in done]
    return order


def woody_bearer(tree: Tree, oid, folded=()) -> tuple[int | None, float]:
    """The woody organ a present organ hangs on, and the arc length along it. An organ attached through buds and
    flowers (a shoot on a bud, a fruit on a flower on a bud) resolves to the branch that bears the chain. An organ on
    a ``folded`` organ (no link of its own) resolves to that organ's bearer, at the folded organ's base."""
    o = tree[oid]
    p, at = o["parent"], o["at"]
    while p is not None and (tree[p]["type"] not in WOODY or p in folded):
        at = tree[p]["at"]
        p = tree[p]["parent"]
    if p is None:
        return None, 0.0
    return int(p), float(at) * tree.length(p)


def organ_link(tree: Tree, oid, segments: list) -> int | None:
    """The link (segment id) an organ rides on: its woody bearer's segment whose span holds the attachment. A bearer
    without links of its own (folded by the budget) passes the organ on to its own bearer."""
    linked = {seg.organ_id for seg in segments}
    folded = frozenset(k for k in tree.woody() if k not in linked)
    bearer, s = woody_bearer(tree, oid, folded)
    if bearer is None:
        return None
    chain = sorted((seg for seg in segments if seg.organ_id == bearer), key=lambda seg: seg.s0)
    if not chain:
        return None
    k = int(np.searchsorted([c.s1 for c in chain], s, side="right"))
    return chain[min(k, len(chain) - 1)].id


def segment_tree_budgeted(tree: Tree, cfg: SegmentationConfig | None = None,
                          max_attempts: int = 8) -> Segmentation:
    """``segment_tree`` under ``cfg.max_links``. Levels >= 1 are coarsened until the tree fits. A tree still over the
    budget after ``max_attempts`` rounds (a grown tree with hundreds of shoots) has its branches folded into their
    bearers' links, shortest first, until it fits. The trunk is never folded.

    Returns the segments, the rules actually used (record them as provenance), the folded organs and whether the
    budget was met. When it was not, the coarsest attempt is returned and the caller should warn.
    """
    cfg = cfg or SegmentationConfig()
    used = cfg
    segments = segment_tree(tree, used)
    attempts = 0
    budget = cfg.max_links
    while budget and len(segments) > budget and attempts < max_attempts:
        used = used.coarsened()
        segments = segment_tree(tree, used)
        attempts += 1
    folded: list = []
    if budget and len(segments) > budget:
        by_length = sorted((k for k in tree.woody() if tree.level(k) >= 1), key=lambda k: (tree.length(k), -tree.level(k)))
        while len(segments) > budget and len(folded) < len(by_length):
            step = max(1, (len(segments) - budget) // 2)   # each folded organ saves at least one link
            folded += by_length[len(folded):len(folded) + step]
            segments = segment_tree(tree, used, folded)
    return Segmentation(segments=segments, config=used, attempts=attempts,
                        budget_met=not budget or len(segments) <= budget, folded=folded)
