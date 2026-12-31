# Realism Loops

Watch a 3D render improve itself. The loop starts from a plain first draft, changes the light, surfaces and camera, compares the result with real places, and undoes whatever doesn't help.

**[Open the live demo](https://thataitechguy.github.io/teleion-realism-loops/)** (needs WebGL2 and a computer with a decent graphics chip; one run takes about 10 to 30 seconds)

| First draft | After learning |
|---|---|
| ![Plain still life](images/still-before.jpg) | ![Still life after learning](images/still-after.jpg) |
| ![Plain loading bay](images/bay-before.jpg) | ![Loading bay after learning](images/bay-after.jpg) |

## How it learns

1. **Propose.** Try 8 small changes to one group of settings.
2. **Judge.** Render 3 training views and score each one with a council of critics.
3. **Challenge.** Render 2 held-out views that were never used to pick a change. If they get worse, roll back.
4. **Remember.** Carry step sizes and directions into the next round. This is the recurrent part.
5. **Recurse.** Refine light and surfaces, then the scene as a whole, then the camera, then everything together.
6. **Stop at enough.** Finish once the render scores like a typical real place.

Every decision goes into a ledger where each entry is hashed with the one before it, so later edits show up.

## The judge

The targets come from 156 views of 26 real places, photographed as CC0 panoramas by [Poly Haven](https://polyhaven.com). The panoramas are viewed through the same virtual camera as the renders. [Sources and ranges](data/bands.json).

| Critic | What it checks |
|---|---|
| Light | Shadows, middle tones, highlights and clipping |
| Color | How strong the colors are |
| Texture | Fine and medium detail, edges and flat areas |
| Depth | Large-scale contrast and variety of tones |
| Combination | Whether the values usually occur together |
| Restraint | Whether a setting is pushed to an extreme (ranges set by hand) |

The score is half the average critic and half the weakest one, so a strong area can't hide a weak one.

## Results

Three scenes, three random seeds each. Scores are for held-out views, out of 100.

| Scene | First draft | After learning | Real places the judge had not seen, median (range) | Audit before | Audit after | Rounds |
|---|---|---|---|---|---|---|
| Stone courtyard | 37 | 91 to 93 | 89 (65 to 97) | 94 | 76 to 92 | 14 to 20 |
| Loading bay | 38 | 89 to 93 | 87 (55 to 99) | 100 | 100 | 13 |
| Still life | 31 | 88 to 89 | 86 (68 to 97) | 99 | 99 to 100 | 13 to 14 |

Across the nine runs the loop kept 105 changes and rolled back 23. The audit is a measurement of edge directions that the loop never sees. It stayed level in two scenes and fell in the courtyard, which fits what you can see: the courtyard's shaded walls still look flat.

## How it fooled us first

![A gloomy courtyard that scored 99](images/fooled.jpg)

The first version scored this courtyard 99 out of 100, higher than most real places. It had pushed surface relief to its limit, drained the light and skipped contact shadows. The held-out views did not catch it, because the trick worked from every angle.

Four changes fixed it:

- **A combination critic**, because each value looked normal on its own.
- **A restraint critic**, for mistakes that pixels can't show.
- **A stopping point.** A render that beats real photos at looking real is a warning sign.
- **A physical link.** The visible sky and the light it gives are now one setting.

A later version still got stuck on two of three courtyard seeds, at 71 and 42. The restraint critic dropped to zero there, so nothing showed the way back. A gentler falloff and reopened step sizes fixed that.

If you build a loop like this, look at the pictures and try several seeds before you trust the score.

Short versions to share: [when 99 was wrong](findings/when-99-was-wrong.md) and [tools beat searching](findings/tools-beat-searching.md).

## Use it on your own scene

[`loop/loop.js`](loop/loop.js) and [`loop/critics.js`](loop/critics.js) have no dependencies. Give the loop your settings and a function that renders and scores them:

```js
import { improve } from './loop/loop.js';

const result = await improve({
  params: { sunHeight: { min: 5, max: 65, start: 45 }, exposure: { min: 0.3, max: 2, start: 1 } },
  group: { name: 'all', params: ['sunHeight', 'exposure'] },
  evaluate: async (values, split) => ({ score: await yourScore(values, split), facets: {}, vetoes: [], audit: 0 }),
  enough: 88,
});
```

It works for anything with sliders and a score you trust: a Blender scene, a shader, a color grade or a sound patch. To pass learning on to the next scene, reuse the same `memory` object. If you know which way a setting should move, pass a [`hint`](art-director#teach-it-your-taste).

Run the tests with `node --test tests/loop.test.mjs`. To measure your own reference places, put `.hdr` panoramas and a `list.json` in `hdr/`, run `python3 tools/serve.py 8000 data .`, open `/tools/measure-places.html`, then run `node tools/calibrate.mjs`.

## More loops

- **[An art director that gives directions](art-director)**: learns a lighting style, with a [live demo](https://thataitechguy.github.io/teleion-realism-loops/art-director/). Critique that says what to change scored 82, 89 and 89 on unseen views. Blind search scored 81, 71 and 86.
- **[What six rounds of fixing taught us](LESSONS.md)**: two film scenes improved by hand, with the score after every round.

## Two related experiments

### A grader that learns

[`grader/`](grader) is a Rust program that learns how to color grade finished images. The 3D scenes don't change. It mixes 8 image filters, scores the result with 18 checks, and keeps a new mix only if 4 unseen images don't get worse. Over 8 generations its held-out score rose from 94.8 to 96.7, and 2 generations were rolled back. That is a small gain from a high start. Build it with `bash grader/build.sh`. The training images are not included, because one shows a car model whose license is not recorded.

### Does better knowledge beat more iteration?

On 29 December 2026 we gave three AI agents the same two scenes to build, a coastal highway and a deep-sea vent, and scored 8 renders from each.

| Agent had | Average score | Renders passing | Time |
|---|---|---|---|
| Nothing | 71.4 | 0 of 8 | 33 minutes |
| Local tools and real assets | 90.5 | 8 of 8 | 26 minutes |
| The same, plus live search of Teleion Intel | 86.9 | 6 of 8 | 32 minutes |

Real assets and tested tools made the biggest difference. Live search improved surface detail but used up time, so that agent finished one fewer improvement pass. It was one run per setup, scored by our own checker, so treat it as a hint.

## Limits

- The critics read pixels. They can't see wrong sizes, bad modeling or a scene that makes no sense.
- The loop tunes 16 settings. It does not change shapes, materials or composition.
- The restraint ranges are a hand-made judgment, written in [`live/scenes.js`](live/scenes.js).
- Tested in Chrome on an Apple silicon Mac only.

## License

MIT. three.js in `vendor/` is MIT, by its authors. The sci-fi models are CC0.
