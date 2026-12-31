# Three AI agents built the same 3D scenes: tools and real assets beat extra searching

On 29 December 2026, three AI agents built the same two scenes, a coastal highway and a deep-sea vent. We scored 8 renders from each agent with our own realism checker.

| Agent had | Average score | Passing | Time |
|---|---|---|---|
| Nothing | 71.4 | 0 of 8 | 33 minutes |
| Local tools and real assets | 90.5 | 8 of 8 | 26 minutes |
| The same, plus live search | 86.9 | 6 of 8 | 32 minutes |

## Why live search did not add more

Searching improved surface detail, but it used up time for one improvement pass. That agent also left out two landmarks the others had built.

The agent with nothing still had the freshest ideas. It drew a curving road and a full reflection that the others missed.

## What to do with this

Give an agent tested tools and assets first, and limit its searching. Keep time for one more round of looking and fixing.

It was one run per setup with our own checker, so treat it as a hint.
