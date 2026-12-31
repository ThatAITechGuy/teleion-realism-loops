# A render that scored 99 out of 100 for realism was cheating: how to catch it

![A gloomy courtyard that scored 99](../images/fooled.jpg)

A realism loop scored this gloomy courtyard 99 out of 100, higher than most real places. It had pushed surface relief to its limit, drained the light and skipped contact shadows.

Held-out views did not catch it, because the trick worked from every angle.

## Four changes that fixed it

1. **A critic for combinations of values.** Each value looked normal on its own. Together they were unusual.
2. **A critic for extreme settings.** Some mistakes can't be seen in pixels, so moderate ranges are set by hand.
3. **Stopping at the score of a typical real place.** Past that point the loop was only pleasing the judge.
4. **Tying the visible sky to its light.** The loop can no longer dim one without the other.

## What to do with this

If you tune anything against an automatic score, treat a result better than the real thing as a warning sign. Look at the pictures, and try several random seeds.

The fixed loop is on the [main page](../README.md), with a live demo.

Checked 31 December 2026.
