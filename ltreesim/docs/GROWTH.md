# Growth: the bud-fate rule, seasons, interpolation and the calendar

`ltreesim/growth.py` turns a key tree into the next key tree with one rule applied to every bud. `ltreesim/interpolate.py`
gives the tree at any time between two key trees and `ltreesim/calendar.py` maps the phenological time `t` to calendar days.
`ltreesim/tools/grow_season.py` drives all three from a dormant tree file.
Settings live in `ltreesim/growth.jsonc`, each described there.

## Phenological time

A season has four key stages, evenly spaced on the stage axis and repeating every season:

| t | stage | what the key tree holds | BBCH |
|---|---|---|---|
| 4n − 4 | dormant | bare wood with buds. In season 1 it is the reconstructed tree, finalized | 00 |
| 4n − 3 | bud_break | bud fates drawn, shoots started (10 %), flower clusters open on floral buds | 53 |
| 4n − 2 | bloom | shoots at 40 % | 65 |
| 4n − 1 | harvest | fruits at full size, shoots finished and budded (bud density plus a terminal bud), radii thickened | 87 |

`t` is real and keeps increasing: `stage = t mod 4`, `season = floor(t / 4) + 1`. Key trees sit at the integers
and derived trees anywhere between. Both are formal files (strict validation, buildable in static or physics mode).
`born_at` and `removed_at` are real: events between key stages are recorded at their exact t in the next key tree.
In the bloom → harvest step these are fruit set, the leaving of the flowers that do not set and thinning, all at petal
fall (10 days after full bloom, about k + 0.15 on the default calendar). In the harvest → dormant step it is picking at
k + 0.1. The generator advances key to key. A prune at a fractional t takes effect at that t and every later key tree
is re-derived from the pruned state.

## The rule (per transition)

Every draw comes from `numpy.random.default_rng([seed, organ id, round(t · 1000)])`: the same tree and seed always
grow the same way, and a different seed gives a sibling.

**Shoot class.** Every woody organ is classed by its length as in MAppleT: S < 5 cm, M 5–20 cm, L > 20 cm (the
trunk is L).

**dormant → bud_break.** Each present bud that bears nothing and formed since the previous bud break draws its fate
once. A dead bud never grows again, and MAppleT likewise decides each axillary bud once. A *terminal* bud (`at = 1`)
draws from MAppleT's Table 1 row of its bearer's class and the tree's age (vegetative long / medium / short, floral, or
death = dead). A *lateral* bud draws from its segment along the bearer, our reduction of MAppleT's branching zones: base 0–0.3 dead only
(Renton et al. 2006: the basal zone holds only latent buds), middle 0.3–0.7 short shoots and some bloom (M 0.05, S 0.35, floral 0.15, dead 0.45), tip 0.7–1 short and medium shoots and bloom (L 0.05, M 0.15, S 0.30, floral 0.30, dead 0.20). A vegetative fate adds a shoot
(branch on the bud, 45° from the bearer's tangent along the bud's direction, a terminal bud continuing the axis,
final length S 3 cm, M 15 cm, L 40 cm ± 30 %, 0.75 mm tip) at 10 % of its length, born at k + 0.1 so that the
derived trees show it emerging. A floral fate opens a cluster: the king flower on the bud's axis and 3–5 laterals 35°
around it (pedicel 2.5 cm, receptacle 3 mm), and at most one bourse shoot, drawn from Table 1's F row: at the default
age a medium one with probability 0.27 or a short one with 0.39 (0.66 together), else none.

**bud_break → bloom.** Shoots elongate to 40 %.

**bloom → harvest.** At petal fall, 10 days after full bloom (MAppleT's flower duration), each cluster sets at most
one fruit, on its king flower, with probability 0.3 (MAppleT's fruit-set probability, one fruit per inflorescence at
most). The other flowers are removed with their pedicels. With a target crop load the set clusters are thinned at
random to that load at the same time. Fruit mass follows the expolinear model of Lakso et al. (1995) with MAppleT's
Fuji parameters, W(d) = C_m / R_m · ln(1 + exp(R_m (d − d_lag))), d days after full bloom (C_m 1.8 g/day, R_m 0.167
/day, d_lag 28 days, 147 days at most, radius from mass at 820 kg/m³): 0.5 g at petal fall, about 191 g at the default
harvest. Shoots finish (100 %) and get lateral buds at the same density by branch level as the reconstructed wood
(`BUDS_PER_CM` 0.3 / 0.2 / 0.1 per cm over 10–95 % of the length, rolled by the leaf spiral, by `place_lateral_buds`, which
the generator also uses) plus a terminal bud at the tip. A short shoot is too short for a lateral bud at that density
and keeps only its terminal bud. Secondary growth: every woody organ's radii from the pipe model with exponent 2.49 over its subtree,
never smaller than before.

**harvest → dormant.** Fruits are picked at k + 0.1, pedicels fall at k + 0.5, short shoots that bore a cluster die
with probability 0.3 (MAppleT's spur death), the tree's age advances by one (capped at 6).

## Visuals by the season

Leaves (`ltreesim.leaves`, `leaf_scale(t)`): none while dormant, emerging from k + 0.1 of dormant → bud_break with the
shoots, 30 % of the blade at bud break, 60 % at bloom, full from bloom + 0.5, falling from harvest + 0.5 to harvest + 0.9. Flowers
(`ltreesim.flowers`, `flower_stage(t)`): a flower organ is drawn as its pedicel with five petals, closed and pink in
bud (until bud_break + 0.6), open and white at bloom, gone from petal fall (`PETAL_FALL_AT`, the growth rule's fruit
set on the default calendar, about bloom + 0.15). The pedicel of a flower that set a fruit stays. Both go into `tree.usd` (`/tree/leaves`, `/tree/flowers`)
and onto the physics asset as per-link pieces. Neither is in the tree file.

**Assets** (`ltreesim/assets.py`, set in the `assets` block of `growth.jsonc` or of a request). `apple` and `flower` name USD
files (Z up, metres, a default prim) referenced once per organ instead of the procedural sphere and petals, the apple
scaled to the fruit's diameter and the flower to `flower_width_m`. `bark` is a seamless sRGB image wrapped around every
trunk and branch tube. Without it the wood is a matte colour.

## Interpolation (`ltreesim.interpolate`)

`interpolate(tree_k, tree_k1, alpha, calendar=None)` reads only the two key files and returns the tree at t = k + alpha
(`key: false`, `derived_from: [k, k + 1]`). The same t always gives the identical tree. Organs match by id. Unchanged
ones are copied. A grown one is cut from the k + 1 polyline to the interpolated length with interpolated radii (what
hangs on it keeps its attachment). One added in the interval emerges from zero size at its `born_at` at its
attachment point. One removed in the interval keeps its `removed_at` and vanishes then. With a calendar, between bloom and harvest a fruit is
sized by the expolinear law at the derived tree's calendar day. Each organ type has its own window inside the interval (`SCHEDULES`: in bloom →
harvest, shoots finish by 0.45, buds form at 0.45–0.6, fruits grow over the whole interval), each organ a start offset
seeded by its id (terminal organs first), with smoothstep easing. Leaves follow their bud. Alpha 0 and 1
reproduce the key trees, and every organ's length and radius are monotone in alpha.

## Calendar (`ltreesim.calendar`)

`day = g(t)`: a monotone cubic (PCHIP) through the key stages' days, inverted by bisection. Default per season,
Geneva NY from late dormancy (~March 25): 0, 21, 46, 180, 365. Season n adds 365 (n − 1). With a daily temperature
series the bud-break and bloom days come from degree-days (base 43 °F from January 1, green tip 101 and full bloom 439
after the Cornell McIntosh phenology tables for Geneva) and harvest keeps its day offset. The curve gives the day each
file records, the time of petal fall and the days after full bloom that size the fruit.

## Sources

Costes, Smith, Renton, Guédon, Prusinkiewicz, Godin (2008) *MAppleT: simulation of apple tree development using
mixed stochastic and biomechanical models*, Functional Plant Biology 35:936–950: Table 1 (GU transitions by year,
two Fuji trees), Table 2 (fruit set 0.3, spur death 0.3, pipe exponent 2.49, 0.75–6 mm apex radius, branching angle
45°), Fig. 3 (calendar), the expolinear fruit model (Lakso et al. 1995). Fišer, Ravi, Benes, Shi, Hirst (2017)
*IMapple: a source-sink developmental model for 'Golden Delicious' apple trees*, Acta Horticulturae 1160: a lateral
bud in each leaf axil and a terminal bud at the tip. Renton, Guédon, Godin, Costes (2006),
J. Exp. Bot. 57:3131–3143: the branching zones MAppleT's lateral fates come from.
