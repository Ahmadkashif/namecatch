# Namecatch

Finds the right patient when the crew spelled the name by ear.

P12 of the voice AI study track: **Whisper Lab**. Private repo.

**Customer:** Ambulance billing firms and operators working self-pay runs.

**Their pain:** "The crew spelled the patient's name by ear, so insurance discovery can't find a match."

**Status:** Not started.

## Run it

From this folder, once it is built:

```
./vl -m p12_whisperlab demo
./vl -m pytest p12_whisperlab -q
```

`./vl` runs the shared voicelab environment on 8 of the 16 cores at low priority.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p12.html`
- `CLAUDE.md`: the rules the building agent follows.
