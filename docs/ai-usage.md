# How AI tools were used

A running log, newest at the bottom.

## Planning and design (Claude Code, Opus)
- Read the challenge email and asked me questions to settle the decisions: interface (CLI + results notebook), test images (free stock), shadow methods (ratio method and a shadow-detection model, both tried), and models (several, not only the BiRefNet family).
- Wrote `docs/design.md`. A separate "builder check" agent read it cold and asked what it would need to guess; both of its questions were answered from the email and added to the doc.
- Wrote the step-by-step plan in `docs/plan.md`. I approved each step before code was written.

## Building (Claude Code, Opus)
- Claude writes the code task by task from the plan, tests first. I approve every commit.
