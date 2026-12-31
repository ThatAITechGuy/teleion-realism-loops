# An art director that gives directions

This loop learns a chosen style: warm and cool light together, clear shapes and a shining floor. **[Open the live demo](https://thataitechguy.github.io/teleion-realism-loops/art-director/)** (one to two minutes per run)

| First draft | The original's winner |
|---|---|
| ![Dim green hall](first.jpg) | ![Hall in cyan, magenta and amber](original.jpg) |

## Directions beat blind search

A normal critic says how good a picture is. This one also says what to change: too hazy means lower the fog, too flat means move the light. Some tries always ignore the advice, so a wrong hint can't trap the search.

All runs started from the same first draft, which scores 35 out of 100 on held-out views.

| Method | Renders | Held-out score, three seeds |
|---|---|---|
| Blind search | about 290 | 81, 71, 86 |
| With directions | about 290 | 82, 89, 89 |
| The original art director, one run | 32 | 88 |

The original, made on 27 December 2026, looked at one camera view only. We tested its winner on three views it had never seen, and it held up: 87 to 90. It is still the most efficient of the three, because its rules were written for this one scene.

One run with directions stalled at 82. It kept a foggy look that scored well enough to survive.

## Teach it your taste

The targets are in [`critic.js`](critic.js) and the directions are in [`director.js`](director.js). To use directions in your own loop, pass a `hint` function:

```js
hint: (values, result) => (result.seen.mean < 96 ? { exposure: +0.2 } : {})
```

The score is taste written as numbers. It doesn't measure realism.
