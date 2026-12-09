"""Growth model: the rules that take one key tree to the next.

A season has four key stages at integer times (``tree.STAGES``: dormant, bud break, bloom, harvest). ``finalize`` makes
a reconstructed tree the first key tree and ``advance(tree, settings)`` returns the next key tree. The rules edit the
tree with ``add``, ``grow`` and ``prune`` (``tree.Tree``). A terminal bud draws its fate by the age of the tree too
(``TABLE_1``). The random draws are seeded by ``(settings.seed, organ id, t)``, so the same tree always grows the same
way.

``ltreesim/docs/GROWTH.md`` gives the rules in full, with their sources.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .tree import STEPS_PER_SEASON as STEPS, Tree, arc_length, is_key, stage_of

# ---------------------------------------------------------------- constants
#: Fate probabilities of a terminal bud (MAppleT: Costes et al. 2008, Table 1, cultivar Fuji) by the tree's year of
#: growth and the length class of the parent: (long, medium, short, floral, dead). The F rows give the bourse shoot
#: of a flower cluster. Year 5, the default, gives the values of Sec. 3.3 of the supplement, "Bud fates". Year 6 uses
#: the values of year 5.
TABLE_1 = {
    2: {"L": (0.50, 0.17, 0.00, 0.33, 0.00), "M": (0.00, 0.00, 0.00, 1.00, 0.00),
        "S": (0.45, 0.00, 0.00, 0.44, 0.11), "F": (0.33, 0.00, 0.50, None, 0.17)},
    3: {"L": (0.25, 0.18, 0.00, 0.57, 0.00), "M": (0.02, 0.23, 0.03, 0.70, 0.02),
        "S": (0.07, 0.07, 0.31, 0.55, 0.00), "F": (0.20, 0.16, 0.27, None, 0.37)},
    4: {"L": (0.34, 0.10, 0.01, 0.51, 0.04), "M": (0.11, 0.14, 0.06, 0.62, 0.07),
        "S": (0.01, 0.08, 0.40, 0.39, 0.12), "F": (0.11, 0.15, 0.33, None, 0.41)},
    5: {"L": (0.21, 0.08, 0.00, 0.71, 0.00), "M": (0.02, 0.04, 0.02, 0.85, 0.07),
        "S": (0.00, 0.02, 0.15, 0.58, 0.25), "F": (0.00, 0.27, 0.39, None, 0.34)},
}
TABLE_1[6] = TABLE_1[5]
AGES = (2, 3, 4, 5, 6)
FATES = ("L", "M", "S", "F", "dead")

#: Fate probabilities of a lateral bud by the segment of its parent it sits on (base, middle, tip), inspired by the
#: branching statistics of apple shoots (Renton et al. 2006). Each entry is (from, to, (long, medium, short, floral,
#: dead)) with the bounds as fractions of the parent's length.
LATERAL_ZONES = (
    (0.0, 0.3, (0.00, 0.00, 0.00, 0.00, 1.00)),   # base: dead only
    (0.3, 0.7, (0.00, 0.05, 0.35, 0.15, 0.45)),   # middle
    (0.7, 1.01, (0.05, 0.15, 0.30, 0.30, 0.20)),  # tip
)

#: Upper length bounds [m] of the short and medium classes. A longer shoot is long.
CLASS_BOUNDS_M = {"S": 0.05, "M": 0.20}
#: Final length [m] of a new shoot of each class.
SHOOT_LENGTH_M = {"L": 0.40, "M": 0.15, "S": 0.03}
SHOOT_LENGTH_SPREAD = 0.3           # +-30 % per shoot
SHOOT_TIP_RADIUS_M = 0.00075        # radius at the tip of a shoot (MAppleT)
SHOOT_BASE_RADIUS_MAX_M = 0.006     # largest base radius of a shoot, at the end of its season (MAppleT)
BRANCHING_ANGLE_DEG = 45.0          # between a lateral shoot and its parent (MAppleT, Table 2)
SHOOT_POINT_STEP_M = 0.02
#: Fraction of its final length that a shoot has at the key stages.
SHOOT_FRACTION = {"bud_break": 0.10, "bloom": 0.40, "harvest": 1.0}
#: Lateral buds per cm of branch for the branch levels 1, 2, and 3 and above, on the reconstructed wood and on the
#: new shoots. The buds are evenly spaced between the fractions ``BUD_START`` and ``BUD_END`` of the branch length.
#: The values are the same as the generator's ``leaves.placement``.
BUDS_PER_CM = (0.3, 0.2, 0.1)
BUD_START, BUD_END = 0.10, 0.95
BUD_LENGTH_M = 0.005
BUD_RADIUS_M = 0.002

#: Flower cluster: the king flower and this many lateral flowers [min, max], the length and radius of a pedicel, the
#: radius of the receptacle, and the angle of the lateral flowers from the axis of the cluster.
LATERAL_FLOWERS = (3, 5)
PEDICEL_M = 0.025
PEDICEL_RADIUS_M = 0.0015
RECEPTACLE_RADIUS_M = 0.003
FLOWER_SPREAD_DEG = 35.0
#: Fruit (MAppleT, Table 2, cultivar Fuji): the probability that a cluster sets a fruit, and the expolinear model of
#: Lakso et al. (1995), W(d) = (C_m / R_m) ln(1 + exp(R_m (d - d_lag))) in g, at d days after bloom up to
#: ``FRUIT_AGE_DAYS``.
FRUIT_SET_P = 0.30
FRUIT_MAX_G_PER_DAY = 1.8           # C_m, the maximum absolute growth rate
FRUIT_RELATIVE_RATE = 0.167         # R_m, the maximum relative growth rate, 1/day
FRUIT_LOST_TIME_DAYS = 28.0         # d_lag, the lost time
FRUIT_AGE_DAYS = 147.0
FLOWER_DAYS = 10.0                  # bloom to petal fall, when the fruit sets
FRUIT_DENSITY_KG_M3 = 820.0
SPUR_DEATH_P = 0.30                 # probability that a short shoot that bore a flower cluster dies (MAppleT, Table 2)
PIPE_EXPONENT = 2.49                # MAppleT, Table 2

#: Times of events inside an interval, as fractions of the step between two key stages.
AT_PICKING = 0.10
AT_BUD_BREAK = 0.10                  # new shoots and flower clusters appear here in the dormant -> bud_break interval


@dataclass
class GrowthSettings:
    """The growth settings, which are not in the tree file. They are the tree's year of growth in ``TABLE_1`` (2 to 6,
    +1 each season), the target crop load (the fruits per tree that the crop is thinned to at fruit set, where None
    thins nothing) and the seed."""

    tree_age: int = 5
    target_crop_load: int | None = None
    seed: int = 0

    def validate(self) -> None:
        if int(self.tree_age) not in AGES:
            raise ValueError(f"tree_age must be one of {AGES} (MAppleT Table 1), got {self.tree_age!r}")
        if self.target_crop_load is not None and int(self.target_crop_load) < 0:
            raise ValueError("target_crop_load must be >= 0")


# ------------------------------------------------------------------ helpers


def shoot_class(tree: Tree, oid) -> str:
    L = tree.length(oid)
    if tree[oid]["type"] == "trunk":
        return "L"
    return "S" if L < CLASS_BOUNDS_M["S"] else ("M" if L < CLASS_BOUNDS_M["M"] else "L")


def rng_for(settings: GrowthSettings, oid, t) -> np.random.Generator:
    return np.random.default_rng([int(settings.seed), int(oid), int(round(float(t) * 1000))])


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])


def _tangent_at(tree: Tree, oid, at: float) -> np.ndarray:
    pts = tree.pts(oid)
    s = arc_length(pts)
    k = int(np.clip(np.searchsorted(s, float(at) * s[-1], side="right") - 1, 0, len(pts) - 2))
    return _unit(pts[k + 1] - pts[k])


def _perp(v, ref) -> np.ndarray:
    out = ref - float(ref @ v) * v
    if np.linalg.norm(out) < 1e-6:
        out = np.array([1.0, 0.0, 0.0]) - v[0] * v
    return _unit(out)


def bearer_of(tree: Tree, bud) -> int:
    """The woody organ a bud sits on (buds sit on trunk or branch directly)."""
    return tree.parent(bud)


# --------------------------------------------------------------------- fates


def tree_age(tree: Tree, settings: GrowthSettings) -> int:
    """The tree's year of growth in ``TABLE_1``: the one in the tree file's ledger, else the settings' starting age.
    It advances by one at each harvest -> dormant step in the file, never in ``settings``, so a step can be retried."""
    return int((tree.ledger or {}).get("tree_age", settings.tree_age))


def fate_probs(tree: Tree, bud, age: int) -> np.ndarray:
    """The probabilities of one bud's fate over ``FATES``: the ``TABLE_1`` row of its parent's length class for a
    terminal bud and the ``LATERAL_ZONES`` segment it sits on for a lateral bud."""
    bearer = bearer_of(tree, bud)
    at = float(tree[bud]["at"])
    if at >= 0.999:
        probs = list(TABLE_1[int(age)][shoot_class(tree, bearer)])
    else:
        probs = next(list(z) for lo, hi, z in LATERAL_ZONES if lo <= at < hi)
    probs = np.clip(np.asarray([float(p or 0.0) for p in probs]), 0.0, None)
    return probs / probs.sum()


def draw_fate(tree: Tree, bud, settings: GrowthSettings, t: float, age: int | None = None) -> str:
    """One bud's fate at bud break: L / M / S shoot, F (floral) or dead."""
    rng = rng_for(settings, bud, t)
    age = tree_age(tree, settings) if age is None else int(age)
    return FATES[int(rng.choice(len(FATES), p=fate_probs(tree, bud, age)))]


def decide_fates(tree: Tree, settings: GrowthSettings, t: float, age: int | None = None) -> dict:
    """The fate of every present bud that bears nothing and formed after the previous bud break (``t - 4``), as
    ``{bud id: fate}``. A bud draws once: a dead one never grows again."""
    fates = {}
    for b in tree.of_type("bud"):
        if tree.children(b) or float(tree[b]["born_at"]) <= float(t) - STEPS - 1e-9:
            continue
        fates[b] = draw_fate(tree, b, settings, t, age)
    return fates


# -------------------------------------------------------------- new organs


def add_shoot(tree: Tree, bud, cls: str, settings: GrowthSettings, t: float, fraction: float, index: int = 0,
              born_at: float | None = None) -> tuple:
    """A new shoot on a bud. It is a straight branch turned ``BRANCHING_ANGLE_DEG`` from the tangent of the bud's parent
    towards the bud's direction (a terminal bud continues the axis). It has ``fraction`` of its final length and is
    born at ``born_at`` (``t`` by default). Returns ``(shoot id, final length)``."""
    rng = rng_for(settings, bud, t + 0.001 + 0.0001 * index)
    bearer = bearer_of(tree, bud)
    at = float(tree[bud]["at"])
    length = SHOOT_LENGTH_M[cls] * (1.0 + SHOOT_LENGTH_SPREAD * rng.uniform(-1.0, 1.0))
    tangent = _tangent_at(tree, bearer, at)
    if at >= 0.999:
        direction = tangent
    else:
        radial = _perp(tangent, tree.direction(bud))
        a = math.radians(BRANCHING_ANGLE_DEG)
        direction = _unit(math.cos(a) * tangent + math.sin(a) * radial)
    if index:   # a further shoot on the same bud turns away from the first one's direction
        u = _perp(direction, np.array([0.0, 0.0, 1.0]))
        direction = _unit(math.cos(0.6) * direction + math.sin(0.6) * u)
    base = tree.tip(bud)
    shoot = tree.add("branch", bud, 1.0, _shoot_polyline(base, direction, length * fraction),
                     _shoot_radii(length * fraction, length), born_at=t if born_at is None else born_at)
    return shoot, length


def _shoot_polyline(base, direction, length) -> np.ndarray:
    n = max(2, int(math.ceil(length / SHOOT_POINT_STEP_M)) + 1)
    return base[None, :] + np.linspace(0.0, max(length, 1e-4), n)[:, None] * direction[None, :]


def _shoot_radii(length_now, length_final) -> np.ndarray:
    n = max(2, int(math.ceil(length_now / SHOOT_POINT_STEP_M)) + 1)
    r_base = SHOOT_TIP_RADIUS_M + (SHOOT_BASE_RADIUS_MAX_M - SHOOT_TIP_RADIUS_M) * min(1.0, length_final / SHOOT_LENGTH_M["L"]) * (length_now / max(length_final, 1e-6))
    return np.linspace(max(r_base, SHOOT_TIP_RADIUS_M), SHOOT_TIP_RADIUS_M, n)


def extend_shoot(tree: Tree, shoot, final_length: float, fraction: float) -> None:
    """Grow a season's shoot to ``fraction`` of its final length along its own direction (``Tree.grow``)."""
    pts = tree.pts(shoot)
    direction = _unit(pts[-1] - pts[0]) if len(pts) > 1 and np.linalg.norm(pts[-1] - pts[0]) > 1e-9 else np.array([0.0, 0.0, 1.0])
    L_now = tree.length(shoot)
    L_new = final_length * fraction
    if L_new <= L_now + 1e-6:
        return
    extra = L_new - L_now
    n_extra = max(1, int(math.ceil(extra / SHOOT_POINT_STEP_M)))
    new_pts = pts[-1][None, :] + np.linspace(0.0, extra, n_extra + 1)[1:, None] * direction[None, :]
    all_pts = np.vstack([pts, new_pts])
    r_old = tree.r(shoot)
    r_base = SHOOT_TIP_RADIUS_M + (SHOOT_BASE_RADIUS_MAX_M - SHOOT_TIP_RADIUS_M) * min(1.0, final_length / SHOOT_LENGTH_M["L"]) * fraction
    s = arc_length(all_pts)
    r_new = np.maximum(r_base - (r_base - SHOOT_TIP_RADIUS_M) * s / max(s[-1], 1e-9), SHOOT_TIP_RADIUS_M)
    r_new[: len(r_old)] = np.maximum(r_new[: len(r_old)], r_old)
    tree.grow(shoot, all_pts, r_new)


def add_cluster(tree: Tree, bud, settings: GrowthSettings, t: float, born_at: float | None = None) -> list:
    """The flower cluster of a floral bud: the king flower on the bud's axis and the lateral flowers around it,
    each a pedicel with its receptacle. Returns the flower ids, the king first."""
    rng = rng_for(settings, bud, t + 0.002)
    axis = tree.direction(bud)
    tip = tree.tip(bud)
    n_lat = int(rng.integers(LATERAL_FLOWERS[0], LATERAL_FLOWERS[1] + 1))
    ids = []
    for i in range(n_lat + 1):
        if i == 0:
            d = axis
        else:
            u = _perp(axis, np.array([0.0, 0.0, 1.0]))
            v = np.cross(axis, u)
            a = 2.0 * math.pi * (i - 1) / n_lat + rng.uniform(-0.3, 0.3)
            s = math.radians(FLOWER_SPREAD_DEG)
            d = _unit(math.cos(s) * axis + math.sin(s) * (math.cos(a) * u + math.sin(a) * v))
        ids.append(tree.add("flower", bud, 1.0, [tip, tip + d * PEDICEL_M], [PEDICEL_RADIUS_M, RECEPTACLE_RADIUS_M],
                            born_at=t if born_at is None else born_at))
    return ids


def fruit_radius_m(mass_g: float) -> float:
    return (3.0 * mass_g * 1e-3 / (4.0 * math.pi * FRUIT_DENSITY_KG_M3)) ** (1.0 / 3.0)


def fruit_mass_g(days_after_bloom: float) -> float:
    """Fruit mass [g] by the expolinear model (Lakso et al. 1995): ``W(d) = C_m / R_m * ln(1 + exp(R_m (d - d_lag)))``,
    ``d`` in days after bloom, capped at ``FRUIT_AGE_DAYS``."""
    d = max(0.0, min(float(days_after_bloom), FRUIT_AGE_DAYS))
    x = FRUIT_RELATIVE_RATE * (d - FRUIT_LOST_TIME_DAYS)
    return FRUIT_MAX_G_PER_DAY / FRUIT_RELATIVE_RATE * (x + math.log1p(math.exp(-x)) if x > 0 else math.log1p(math.exp(x)))


def add_fruit(tree: Tree, flower, t: float, mass_g: float | None = None) -> int:
    d = tree.direction(flower)
    down = np.array([0.0, 0.0, -1.0])
    hang = _unit(0.3 * d + 0.7 * down)
    r = fruit_radius_m(fruit_mass_g(FLOWER_DAYS) if mass_g is None else mass_g)
    rec = tree.tip(flower)
    return tree.add("fruit", flower, 1.0, [rec, rec + hang * r], [PEDICEL_RADIUS_M, r], born_at=t)


def grow_fruit(tree: Tree, fruit, mass_g: float) -> None:
    pts = tree.pts(fruit)
    r_old = tree.r(fruit)
    r = max(fruit_radius_m(mass_g), float(r_old[-1]))
    d = _unit(pts[-1] - pts[0])
    tree.set_geometry(fruit, [pts[0], pts[0] + d * r], [r_old[0], r])


def bud_direction(pts: np.ndarray, s: np.ndarray, si: float, roll_deg: float) -> np.ndarray:
    """Unit direction out of a branch at arc position ``si``: perpendicular to the tangent, rolled ``roll_deg`` about it
    from the up-most normal."""
    k = int(np.clip(np.searchsorted(s, si, side="right") - 1, 0, len(pts) - 2))
    t = pts[k + 1] - pts[k]
    t = t / max(np.linalg.norm(t), 1e-12)
    up = np.array([0.0, 0.0, 1.0])
    n0 = up - float(t @ up) * t
    if np.linalg.norm(n0) < 1e-3:
        n0 = np.array([1.0, 0.0, 0.0]) - float(t[0]) * t
    n0 /= np.linalg.norm(n0)
    b0 = np.cross(t, n0)
    a = np.radians(roll_deg)
    return np.cos(a) * n0 + np.sin(a) * b0


def place_lateral_buds(tree: Tree, branch, buds_per_cm=BUDS_PER_CM, start: float = BUD_START, end: float = BUD_END,
                       born_at: float | None = None) -> int:
    """Evenly spaced lateral buds along one branch at ``buds_per_cm`` of its level, between the start and end fractions
    of its length. Each is turned from the one before by the divergence angle of the spiral phyllotaxis (137.5 deg).
    Returns the number added."""
    per_cm = list(buds_per_cm)
    density = 100.0 * float(per_cm[min(tree.level(branch) - 1, len(per_cm) - 1)])   # per cm -> per m
    pts = tree.pts(branch)
    s = arc_length(pts)
    s_lo, s_hi = float(start) * float(s[-1]), float(end) * float(s[-1])
    n = int((s_hi - s_lo) * density)
    for i in range(n):
        si = s_lo + (i / max(n - 1, 1)) * (s_hi - s_lo)
        at = float(si / s[-1]) if s[-1] > 0 else 0.0
        base, direction = tree.point_at(branch, at), bud_direction(pts, s, si, i * 137.5)
        tree.add("bud", branch, at, [base, base + BUD_LENGTH_M * direction], [BUD_RADIUS_M, BUD_RADIUS_M], born_at=born_at)
    return n


def place_buds_on_shoot(tree: Tree, shoot, t: float) -> int:
    """A finished shoot gets its lateral buds and a terminal bud at its tip. A short shoot carries only the latter."""
    n = place_lateral_buds(tree, shoot, born_at=t)
    tip = tree.tip(shoot)
    tree.add("bud", shoot, 1.0, [tip, tip + BUD_LENGTH_M * _tangent_at(tree, shoot, 1.0)], [BUD_RADIUS_M, BUD_RADIUS_M],
             born_at=t)
    return n + 1


def pipe_radii(tree: Tree, exponent: float = PIPE_EXPONENT) -> int:
    """Secondary growth at harvest. Every woody organ gets its radii from the pipe model over its subtree, never
    smaller than before (``Tree.grow`` with the same polyline)."""
    woody = tree.woody()
    new_r = {}
    for k in sorted(woody, key=lambda k: -tree.level(k)):
        pts, rad = tree.pts(k), tree.r(k)
        s = arc_length(pts)
        children = [c for c in tree.children(k) if tree[c]["type"] in ("branch",)]
        shoots = [c for c in tree.of_type("branch") if tree.parent(c) is not None and tree[tree.parent(c)]["type"] == "bud"
                  and tree.parent(tree.parent(c)) == k]
        r_tip = max(float(rad[-1]), SHOOT_TIP_RADIUS_M)
        load = np.full(len(pts), r_tip ** exponent)
        for c in children + shoots:
            s_c = (float(tree[c]["at"]) if c in children else float(tree[tree.parent(c)]["at"])) * float(s[-1])
            r0 = float(new_r.get(c, tree.r(c))[0])
            load[s <= s_c + 1e-9] += r0 ** exponent
        r_pipe = load ** (1.0 / exponent)
        r_new = np.maximum(np.maximum.accumulate(r_pipe[::-1])[::-1], rad)
        new_r[k] = r_new
    for k, r in new_r.items():
        tree.grow(k, tree.pts(k), r)
    return len(new_r)


# -------------------------------------------------------------- transitions


def advance(tree: Tree, settings: GrowthSettings, calendar=None) -> Tree:
    """The next key tree from a key tree. ``calendar`` (``calendar.Calendar``) gives the tree's calendar day, the time
    of petal fall and the days of fruit growth."""
    settings.validate()
    if tree.t is None or not is_key(tree.t) or not tree.key:
        raise ValueError("advance needs a key tree (integer t, key: true)")
    stage = stage_of(tree.t)
    out = tree.copy()
    out.t = float(tree.t) + 1.0
    out.key = True
    out.derived_from = None
    if stage == "dormant":
        _dormant_to_bud_break(out, settings)
    elif stage == "bud_break":
        _bud_break_to_bloom(out)
    elif stage == "bloom":
        _bloom_to_harvest(out, settings, calendar)
    else:
        _harvest_to_dormant(out, settings)
    if calendar is not None:
        out.day = calendar.day(out.t)
    problems = out.validate()
    if problems:
        raise ValueError("growth produced an invalid tree: " + "; ".join(problems[:5]))
    return out


def _dormant_to_bud_break(out: Tree, settings: GrowthSettings) -> None:
    t = out.t
    born = t - 1.0 + AT_BUD_BREAK        # shoots and clusters appear early in the interval and grow to the key stage
    age = tree_age(out, settings)
    fates = decide_fates(out, settings, t, age)
    finals, clusters = {}, {}
    for b, fate in fates.items():
        if b not in out or not out.present(b) or out.children(b):
            continue
        if fate in ("L", "M", "S"):
            shoot, final = add_shoot(out, b, fate, settings, t, SHOOT_FRACTION["bud_break"], born_at=born)
            finals[shoot] = final
        elif fate == "F":
            clusters[b] = add_cluster(out, b, settings, t, born_at=born)
            # the bourse shoot of the cluster: long, medium, short or none (the F row of TABLE_1)
            row = TABLE_1[age]["F"]
            succ = np.array([row[0], row[1], row[2], row[4]], float)
            k = int(rng_for(settings, b, t + 0.003).choice(4, p=succ / succ.sum()))
            if k < 3:
                shoot, final = add_shoot(out, b, ("L", "M", "S")[k], settings, t, SHOOT_FRACTION["bud_break"], born_at=born)
                finals[shoot] = final
    led = dict(out.ledger or {})
    led.update({"season": out.season, "tree_age": age, "fates": {str(k): v for k, v in fates.items()},
                "shoot_final_m": {str(s): round(v, 4) for s, v in finals.items()},
                "clusters": {str(b): ids for b, ids in clusters.items()}})
    out.ledger = led


def _bud_break_to_bloom(out: Tree) -> None:
    finals = {int(k): float(v) for k, v in (out.ledger or {}).get("shoot_final_m", {}).items()}
    for shoot, final in finals.items():
        if shoot in out and out.present(shoot):
            extend_shoot(out, shoot, final, SHOOT_FRACTION["bloom"])


def _bloom_to_harvest(out: Tree, settings: GrowthSettings, calendar) -> None:
    t = out.t
    t_prev = t - 1.0                    # bloom
    # petal fall, FLOWER_DAYS after bloom: each cluster sets at most one fruit, on its king flower
    if calendar is not None:
        t_set = float(calendar.t(calendar.day(t_prev) + FLOWER_DAYS))
        days = calendar.day(t) - calendar.day(t_prev)
    else:
        days = 134.0
        t_set = t_prev + FLOWER_DAYS / days
    clusters = {}
    for fl in out.of_type("flower"):
        clusters.setdefault(out.parent(fl), []).append(fl)
    kings = [min(fls) for b, fls in sorted(clusters.items())
             if rng_for(settings, min(fls), t_set).random() < FRUIT_SET_P]
    thinned = []
    if settings.target_crop_load is not None and len(kings) > int(settings.target_crop_load):
        rng = np.random.default_rng([int(settings.seed), int(round(float(t) * 1000))])
        keep = set(rng.choice(kings, size=int(settings.target_crop_load), replace=False).tolist())
        thinned = [k for k in kings if k not in keep]
        kings = [k for k in kings if k in keep]
    for b, fls in clusters.items():
        for fl in fls:
            if fl not in kings:
                out.prune(fl, t_set)
    mass = fruit_mass_g(days)
    for fl in kings:
        f = add_fruit(out, fl, t_set)
        grow_fruit(out, f, mass)
    # The shoots reach their final length and get their buds. The wood thickens.
    finals = {int(k): float(v) for k, v in (out.ledger or {}).get("shoot_final_m", {}).items()}
    for shoot, final in finals.items():
        if shoot in out and out.present(shoot):
            extend_shoot(out, shoot, final, SHOOT_FRACTION["harvest"])
            place_buds_on_shoot(out, shoot, t_prev + 0.5)
    pipe_radii(out)
    led = dict(out.ledger or {})
    led.update({"season": out.season, "crop": {"clusters": len(clusters), "set": len(kings) + len(thinned),
                "thinned": len(thinned), "at_harvest": len(out.of_type("fruit")), "fruit_mass_g": round(mass, 1),
                "t_set": round(t_set, 4)}})
    led.pop("shoot_final_m", None)
    led.pop("clusters", None)
    out.ledger = led


def _harvest_to_dormant(out: Tree, settings: GrowthSettings) -> None:
    t = out.t
    t_prev = t - 1.0
    picked = 0
    for f in out.of_type("fruit"):
        out.prune(f, t_prev + AT_PICKING)
        picked += 1
    for fl in out.of_type("flower"):   # the pedicels fall with the leaves
        out.prune(fl, t_prev + 0.5)
    # a short shoot that bore a flower cluster dies with probability SPUR_DEATH_P
    died = 0
    for s in out.of_type("branch"):
        if shoot_class(out, s) != "S":
            continue
        bore = any(out[c]["type"] == "bud" and any(out[g]["type"] == "flower" for g in out.children(c, present=False))
                   for c in out.children(s, present=False))
        if bore and rng_for(settings, s, t_prev + 0.9).random() < SPUR_DEATH_P:
            out.prune(s, t_prev + 0.9)
            died += 1
    led = dict(out.ledger or {})
    led.update({"season": out.season, "picked": picked, "spurs_died": died,
                "tree_age": min(max(AGES), tree_age(out, settings) + 1)})   # the tree is a year older, settings untouched
    led.pop("crop", None)
    out.ledger = led


def finalize(tree: Tree, t: float = 0.0, drop_unattached: bool = True) -> Tree:
    """A reconstructed dormant tree (``t: null``) as the first key tree: every organ is born at ``t``. Unattached
    fragments are left out (``drop_unattached``): a key tree has none."""
    out = tree.copy()
    loose = out.unattached()
    if loose and not drop_unattached:
        raise ValueError(f"{len(loose)} organs are still unattached: finish the tree first")
    for k in loose:
        for g in out.subtree(k, present=False):
            out.organs.pop(g, None)
            out._children.pop(g, None)
    for o in out.organs.values():
        o["born_at"] = float(t)
    out.t = float(t)
    out.key = True
    out.derived_from = None
    problems = out.validate()
    if problems:
        raise ValueError("; ".join(problems[:5]))
    return out
