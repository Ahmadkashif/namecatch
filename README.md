# Namecatch

Finds the right patient when the crew spelled the name by ear.

P12 of a 20-build voice AI portfolio: **Whisper Lab**. Written with Claude Code; `CLAUDE.md` holds the rules the agent follows.

**Customer:** Ambulance billing firms and operators working self-pay runs.

**The problem, in their words** (paraphrased from research notes): "The crew spelled the patient's name by ear, so insurance discovery can't find a match."

**Status:** built. 51 tests pass and 3 are expected failures, each with its measured reason.

## What it measured

198 spoken notes with surnames the tuning never saw, transcribed by Whisper `base.en`. Each is searched on an invented roster of 10,000 people, five times: four with the patient on it and one without. That gives 792 searches with the patient present and 198 with the patient missing. Ranges are 95% intervals over surnames.

| Method | Top 1 % | Top 5 % | Right patient named % | Missing patient: a stranger named % |
|---|---|---|---|---|
| Strict lookup on the raw text | 56.9 | 57.6 | 56.4 | 19.7 |
| Edit distance | 92.8 | 97.7 | 74.2 | 8.1 |
| Sounds-like code (Metaphone) | 95.1 | 97.6 | 87.5 | 10.1 |
| Both | 96.8 | 98.5 | 80.3 | 11.1 |

**Caveat on this table:** the notes are spoken by synthetic voices that read names by English spelling rules. That may favour Metaphone, which is also built on spelling rules.

- **Forgiving the spelling is the big win.** It adds 40.9 points (32.3 to 50.0) to the top 5 over a strict lookup.
- **Adding sounds to edit distance is a small one.** At the frozen cutoff, adding sounds names 6 more right patients in 100, and 3 more strangers. At the same stranger rate it still names 5 more. As ranking only, first place gains 4.0 points (1.5 to 7.3).
- **Spelling the name out loud helps more than either.** Whisper writes 57.6% of surnames exactly right when they are said whole, and 95.5% when they are spelled.
- **A prompt helps only if the right name is in it.** With the day's run sheet as the prompt, 86.9% of surnames are right. With 20 other names, 57.1%.
- **Names that break the spelling rules are harder.** On 20 of them, the sounds-like code finds 73.8% in the top 5 and edit distance finds 85.0%.

Three targets I set before the runs were missed. All three are expected failures in the tests. The first two:

- **Sounds should lift the top 5 by a clear margin.** The gain over edit distance is 0.8 points (0.0 to 1.8).
- **At most 10% of missing patients should get a stranger.** It is 11.1% (5.5 to 17.7).

The matching rules, the cutoffs and the weights were frozen in commits `ea496da` and `abf08c5` before any test name was searched.

The third is about tuning Whisper on accented speech.

### Tuning on accents

I tuned `base.en` on 1,489 clips of EdAcc, from 52 speakers, and tested on 461 clips from 28 other speakers. The target was 15% fewer word errors.

| Model | Accented WER % | Read speech WER % | Accented WER %, clips where no model loops |
|---|---|---|---|
| `base.en`, as published | 26.2 (22.6 to 30.0) | 4.2 | 26.1 |
| `base.en`, top layers tuned | 26.8 (20.5 to 36.9) | 4.4 | 23.3 |
| `base.en`, LoRA, 120 steps | 35.3 (22.6 to 51.1) | 4.4 | 23.4 |
| `small.en`, as published | 22.6 (19.6 to 26.5) | | 22.7 |

- **Missed.** The tuned model gets stuck on 11 of 461 clips and repeats a phrase until its limit. One clip of 3 words earns 221 errors.
- Without the looping clips it is 11% better. I looked at that after seeing the result, so it explains the miss and doesn't replace it.
- Whisper's own retry for loops brings the tuned model to 26.5%. The worst clip still loops.
- **Test on speakers from training and tuning looks 20% better.** That leak would have passed the target.
- A bigger model, untouched, beats every tuned one.

### When Whisper goes wrong

- **It writes when nobody speaks.** `base.en` wrote text for 299 of 300 clips without speech, mostly "okay" or "you". A voice detector in front cuts that by 98%. With two more checks it is 99%.
- **Loops wreck long recordings.** On 30 minutes with silent gaps it scores 35.4% WER, and one stuck phrase fills most of the last five minutes. Without memory of earlier text it scores 25.8% and still loops. With a voice detector first there are no loops, but more words go missing.
- **Speed.** faster-whisper with 8-bit numbers needs 0.17 seconds of work per second of audio on `base.en`. OpenAI's own code needs 0.44.
- **Streaming.** With a new run each second, the middle word is final 3.8 seconds after it is said on `base.en`, and 2.1 on `tiny.en`. The first timed run looped and scored 247% WER. I added a guard after seeing that. The looping run is kept in `outputs/stream_no_guard.txt`. Two guarded runs at the same setting scored 10.5% and 6.8%.

Timings were measured on 8 logical CPUs that share physical cores with other work.

## Run it

From this folder:

```
./vl -m p12_whisperlab fetch --list    # sizes and licences first
./vl -m p12_whisperlab fetch
./vl -m p12_whisperlab demo            # one crew note, one wrong name, five candidates
./vl -m pytest p12_whisperlab -q
```

More things to try:

```
./vl -m p12_whisperlab match --name Reel --first Aaron --age 65 --plant Aaron,Riehl,68
./vl -m p12_whisperlab match-bench --no-age
./vl -m p12_whisperlab break --inject speaker-leak
./vl -m p12_whisperlab stream --clips 3 --show
./vl -m p12_whisperlab all --only match_test     # rebuild one saved output
```

`./vl` runs the shared environment of the study-track workspace on 8 of the 16 cores at low priority. Outside that workspace, use any Python 3.12 environment with numpy, scipy, torch (CPU) and the packages in `requirements-extra.txt`.

## What it does not show

- The roster is invented and no billing firm was involved. Match rates on real claims will differ.
- The research notes don't say that crews dictate names. That is my guess. Typed names were tried with made-up errors only.
- Every note is one clean sentence from a synthetic voice, with no siren and no road noise. British voices use espeak's plain "en" setting, because it has no voice called "en-gb".
- The spec asks for `whisper-small` tuned on a GPU. This is `base.en`, tuned on a CPU on part of EdAcc. These are not scores for the full benchmark.
- The large turbo model was not run. It needs another 1.6 GB and more memory than the shared machine could spare.
- Each accent has one to four speakers, so no single accent's score proves anything.
- The tuned model is not published. See `MODEL_CARD.md`.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p12.html`
- `MODEL_CARD.md`: the tuned Whisper model, its data and its scores.
- `CLAUDE.md`: the rules the building agent follows.

## Licence

Code and docs: MIT (see `LICENSE`). Third-party data and anything derived from it keep their own licences, listed in `NOTICE.md`.

## Contributing

Commits and pull requests follow `~/Desktop/code/GITHUB-WORKFLOW.md`. Read it before any git or GitHub command.
