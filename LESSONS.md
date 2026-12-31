# What six rounds of fixing taught us

Before the automatic loop, we improved two film scenes by hand. Each round was rendered, scored by our older realism checker, and kept in a log. The scenes are not included, because the licenses of some aircraft models are not recorded.

## Carrier deck at sea: 64 to 88 in six rounds

| Round | Score | What changed |
|---|---|---|
| 1 | 64.5 | First build |
| 2 | 71.0 | Real deck texture, small puddles, a sky that lights the scene |
| 3 | 76.2 | Markings fixed in place on the deck, storm clouds lit from behind |
| 4 | 85.3 | Found that the ship's hull was covering the detailed deck, and lowered it |
| 5 | 85.3 | New camera angle and darker clouds. No gain, and one shot got worse |
| 6 | 88.3 | Reframed that one shot, which rose from 76.5 to 88.6 |

## Flooded swimming hall: 87 to 93 in three rounds

| Round | Score | What changed |
|---|---|---|
| 1 | 86.7 | First build |
| 2 | 89.9 | Tiles at real size, broken concrete with bent steel bars, sealed gaps in the walls |
| 3 | 93.5 | Balanced daylight, softer shadows, more spray and dust |

## Lessons

1. **Look for hidden work first.** The biggest gain, 9 points in one round, came from uncovering detail that was already there.
2. **Fix the worst shot, not the average.** Round 6 changed one shot out of four and raised the total by 3 points.
3. **A flat round is information.** Round 5 changed several things at once and gained nothing. The log showed which shot had dropped.
4. **Real scale matters.** Tiles, rivets and deck markings at true size helped more than extra polygons. The carrier scene gained 24 points with almost the same triangle count.
5. **Light comes before detail.** The last gain in the hall came from daylight and shadows, not from new objects.

## An ensemble that knows when to stop

We also blended up to 11 ways of approximating one picture. Four rounds raised its accuracy from 44.2 to 45.1 dB. A deliberately aggressive fifth step made it worse, 44.5 dB, and was rolled back automatically. The gain is small. The useful part is the test: try one step you expect to fail, and check that your rollback works.
