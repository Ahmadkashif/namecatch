# Plan: P12 Whisper Lab (Namecatch)

Status: waiting for approval. No build code is written. Nothing is downloaded or installed.

"Probe" marks a number from a throwaway script on this machine on 23 Dec 2026, with random weights, 4 threads and other work running. "Estimate" marks arithmetic or a guess. Neither goes in the deck.

## a. Scope

The brief wins, so the name lab and the roster matcher come first and get the most space.

Built from scratch:

1. **The matcher**: edit distance, first-name and age scores, the combined score, top-5 ranking, and a "no safe match" answer.
2. **The mock roster**: invented people, seeded.
3. **The name lab**: surnames spoken whole and spelled, with and without a names prompt.
4. **Whisper fine-tune** on accented speech, scaled down for CPU, with a check for forgetting.
5. **Hallucination lab**, long-form test, speed test, and file-based streaming with LocalAgreement.

Used as libraries: Whisper weights, faster-whisper, `transformers`, `peft`, Silero VAD, Kokoro, Double Metaphone (section e). `rapidfuzz` only checks our edit distance.

### What the headline must be honest about

- **"Raw text" has two meanings, so both are shown.** Exact text match is what a strict lookup does, and it is easy to beat. Edit distance with no phonetics is the fair rival. If phonetics adds nothing over edit distance, the deck says so.
- **Misspellings must not come from the matcher's own rules.** If I wrote sound-alike rules and then matched with sound-alike rules, the score would be circular. So the main test set is what Whisper really wrote after hearing a name. A second set, made with hand-written by-ear rules, is scored apart and labelled as mine.
- **Some patients are not on the roster.** One query in five has no right answer. A wrong match bills a stranger's insurance, so the table also shows how often the matcher names someone wrongly.
- **Roster size changes the score.** The headline uses 10,000 people. A sweep covers 1,000 and 50,000. A real payer's file holds far more, and the deck says so.
- **From the brief:** the vault doesn't say names are dictated (inferred), and its 30% to 45% match rates are estimates. Neither is presented as a finding.

### Changed from the spec

| Spec | Here | Why |
|---|---|---|
| Fine-tune whisper-small for 2,000 to 4,000 steps on a T4 | `base.en`, about 450 steps on CPU | No GPU and no outside accounts. The full recipe stays as flags |
| LoRA on large-v3-turbo | LoRA on `base.en` | Too heavy here |
| Turbo baseline and speed | `small.en`, already on disk. See question 3 | P13 found turbo too heavy |
| Push to the HF Hub | A model card in the repo, weights in `data/` | Owner follow-up |
| 300 clips from MUSAN and ESC-50 | 300 from DEMAND, ESC-50, silence and generated noise | MUSAN is one 11 GB file. **No music is tested apart from it**, and the deck says so |
| Notebook | A command and a deck slide | Same as earlier builds |
| Microphone, SimulStreaming | Files only, our own LocalAgreement | As instructed. AlignAtt is explained, not run |
| Calm-Whisper, pruning, whisper.cpp | Not built | Stretch or optional |

Published T4 and large-model numbers are cited as **not reproduced here**.

## b. Files

All in `p12_whisperlab/`.

| File | What it holds |
|---|---|
| `__init__.py`, `console.py`, `__main__.py` | Constants, paths, tables, the CLI and `all` |
| `fetch.py` | Downloads with pinned revisions, prints size and licence first |
| `stats.py` | WER, paired and per-speaker bootstrap |
| `asr.py` | One interface to faster-whisper, with a result cache |
| `names.py` | Census name lists, the dev and test name split |
| `roster.py` | The mock roster |
| `speak.py` | Kokoro: names in a sentence, names spelled out |
| `namelab.py` | Whole or spelled, three prompts, name accuracy |
| `spelling.py` | Turns "K O W A L" and "K-O-W-A-L" into a name; by-ear rules |
| `phonetic.py`, `match.py` | Metaphone codes; edit distance, scores, ranking |
| `match_bench.py` | The headline table, ablations, roster sweep |
| `accents.py` | EdAcc clips and speaker-disjoint splits |
| `finetune.py` | Training: `top`, `lora` or `full` |
| `accent_bench.py` | WER per accent, LibriSpeech check |
| `hallucinate.py`, `longform.py` | The two failure labs |
| `speed.py`, `pseudo_stream.py` | Real-time factor, commit lag |
| `faults.py`, `plots.py`, `demo.py` | Faults, figures, demo |
| `tests/`, `outputs/` | Section f, and the real stdout |

Nothing is imported from another project. Models and audio on disk from P13, P14, P16 and P5 are read only.

## c. CLI and faults

Run as `./vl -m p12_whisperlab <subcommand>`. Every random step takes `--seed`.

| Subcommand | Main flags |
|---|---|
| `demo` | `--no-pause`, `--no-play`, `--note` |
| `fetch` | `--what` |
| `roster` | `--size 10000`, `--show 10` |
| `match` | `--name`, `--first`, `--age`, `--method exact\|edit\|phonetic\|both`, `--top 5`, `--min-score`, `--age-spread` |
| `match-bench` | `--source heard\|typed`, `--size`, `--no-age`, `--no-first`, `--absent-pct 20`, `--split dev\|test` |
| `namelab` | `--style whole\|spelled`, `--prompt none\|other-names\|list`, `--list-size 20`, `--voice`, `--model` |
| `finetune` | `--method`, `--steps`, `--lr`, `--batch`, `--rank`, `--max-minutes 18`, `--resume` |
| `accents` | `--weights base\|tuned\|lora`, `--set edacc\|librispeech` |
| `hallucinate` | `--gate none\|thresholds\|vad\|bag\|all`, `--source` |
| `longform` | `--mode sequential\|batched`, `--no-condition`, `--minutes` |
| `speed` | `--engine`, `--model`, `--compute int8\|float32`, `--threads` |
| `stream` | `--file`, `--chunk-ms`, `--model`, `--agree 2` |
| `break`, `plots`, `all` | `--inject`, `--only` |

| Fault, `--inject` | What to look for |
|---|---|
| `right-name-in-prompt` | The prompt holds the answer: name accuracy jumps, and the score means nothing |
| `exact-only` | One wrong letter and the patient vanishes |
| `no-floor` | A patient who isn't on the roster gets a confident stranger |
| `no-vad` | Text appears from silence |
| `speaker-leak` | Training speakers in the test set: WER looks better than it is |

## d. Data and downloads

**New, about 2.2 GB of the 5 GB budget (estimate):**

| Item | Size | Licence |
|---|---|---|
| EdAcc validation, about 40 row groups read by range request | about 1.6 GB | CC BY-SA |
| EdAcc test, about 8 more row groups for more speakers | about 0.3 GB | CC BY-SA |
| `openai/whisper-base.en`, the trainable format | 293 MB | to be confirmed on the card before download |
| 1990 Census surnames, and female and male first names | a few MB | US government work |

The 2010 surname file was refused by census.gov today. The 1990 files open, and they come with first names and frequencies.

**On disk already, checked today, read only:**

| Item | Found |
|---|---|
| P13 EdAcc test slices | 800 rows, 1.29 h, 18 speakers. 407 rows (0.75 h) from 17 speakers are plain sentences of 3 or more words |
| faster-whisper `base.en`, `tiny.en` (P16), `small.en` (P13) | complete |
| `openai-whisper` base.en (P14), Kokoro model (P5), 8 English voices (P13) | complete |
| LibriSpeech test-clean (P14), DEMAND four scenes (P13), ESC-50 | present |
| faster-whisper `base.en` in `~/.cache/huggingface` | broken download, not used, not touched |

**Never committed:** any audio or model, EdAcc text longer than a short quoted example, and anything from ESC-50 except scores. The "bag of hallucinations" we print is built from DEMAND, silence and generated noise only, so no ESC-50 output is published.

**Deck audio:** Kokoro names only, plus LibriSpeech if a clip is needed. No EdAcc, ESC-50 or DEMAND audio.

**Name lab size:** 150 surnames in three frequency bands, 50 for tuning and 100 for the test, 2 voices each, whole and spelled. The names are fixed before any result is seen.

**Roster:** first names and surnames are drawn from the census lists. Dates of birth and member IDs are invented. Any match with a real person is chance. No phone numbers, no addresses.

## e. Packages

| Package | Dry run today | Why |
|---|---|---|
| `Metaphone==0.6` | adds one package, changes nothing installed | Double Metaphone, BSD |

`faster-whisper`, `ctranslate2`, `peft`, `transformers`, `silero-vad`, `jiwer` and `rapidfuzz` are installed. `evaluate` would add six packages and isn't needed, because `jiwer` is there. The text normalizer comes from `openai-whisper`.

## f. Tests against the acceptance criteria

A missed threshold becomes a strict `xfail` with the measured reason. All thresholds below are set now, before any run.

| Criterion | Test |
|---|---|
| Brief: top-1 and top-5, raw against phonetic | Table is complete for 4 methods. "Both" beats exact match on top-5 with separate intervals |
| Phonetics is worth having | "Both" beats edit distance alone on top-5, paired interval above zero |
| Wrong matches are controlled | At the cutoff chosen on dev, wrong names for absent patients stay at or under 10% on test |
| [E] 15% relative WER cut on EdAcc | Tuned against zero-shot `base.en`, same normalizer, N per accent. **Likely to miss** at this scale |
| [E] LibriSpeech loses 1.0 point at most | 200 test-clean clips, paired |
| [S] Zero-shot hallucination rate | Measured and shown beside the paper's 40.3%, which used other data |
| [E] Mitigations cut it by half | Bag built on one half of the clips, scored on the other. Words lost on real speech are shown beside it |
| Long-form | At least one loop or drift case, with its cause |
| [S] int8 speed on CPU | Saved for `base.en` and `small.en` |
| [S] Streaming lag | Median and slowest 5%, measured |
| Units | Edit distance equals `rapidfuzz`; Metaphone on known pairs; spelled-letter parsing; roster is seeded and invented; no speaker is in both train and test; LocalAgreement never takes a word back; each fault shows its symptom |

## g. Demo, about 5 minutes

1. A crew note is spoken by a synthetic voice: a name, and "about seventy".
2. Whisper writes the name wrong. The note is shown.
3. Exact lookup: nothing found.
4. **Top 5 roster matches with scores**, split into sound, spelling, first name and age.
5. The same name spelled out, then with a names prompt.
6. A patient who isn't on the roster: the matcher says "no safe match".
7. Whisper on silence, with and without the gate.
8. The saved table, and what this does not prove.

The demo name is picked from the tuning names, so the demo is not chosen from test results.

## h. Deck outline, about 24 slides

1. Title and four measured numbers
2. Watch it run
3. The customer, and what is inferred
4. Whisper in one picture: 30 s windows, encoder, decoder, special tokens
5. Why names are hard: tokens and rare words
6. Whole or spelled, with and without a prompt, with audio
7. Why a prompt can't hold a roster
8. Double Metaphone (**live**: type a name, see its codes)
9. Edit distance (**live** grid)
10. The combined score and age (**live** sliders)
11. The headline table
12. Patients who aren't there (**live** cutoff)
13. Roster size
14. Fair accent testing: speakers, N, normalizer
15. Fine-tuning on a CPU: what was frozen and why
16. Accent results and forgetting
17. Full tuning against LoRA
18. Text from silence (**live** gates)
19. Long audio: loops and drift
20. Speed
21. Streaming and LocalAgreement (**live**)
22. Break it
23. Code map and acceptance table
24. Numbers to know, defend it, quiz, your day

P10 and P11 are named where the deck draws on them. P11 is not finished.

## i. Compute, memory and windows

**Training probe**, `base.en`:

| Setup | Seconds per step | Peak memory |
|---|---|---|
| Everything, 30 s input, batch 4 | 8 to 11 | 3.7 GB |
| LoRA, 30 s input, batch 4 | 9 to 12 | not measured apart |
| Top 2 encoder layers and decoder, lower layers cached, batch 8 | 7 to 10 | 3.0 GB |
| Decoder only, cached, batch 8 | 3 | 2.2 GB |

So the plan freezes the lower 4 encoder layers and stores their output once. That keeps the 30 s input Whisper uses at run time and handles twice the clips per step. The cost is about 3 GB of cache for 2,000 clips, and no input augmentation. Weights are random in the probe, so only time and memory count.

| Work | Expected (estimates) |
|---|---|
| `match-bench`, `roster` | seconds to 2 min |
| `namelab`: 600 clips, 3 prompts | about 100 min on one thread, in resumable steps under 3 min |
| Cache lower encoder layers | 30 to 60 min, resumable |
| `finetune --method top`, 3 stages of 18 min | about 450 steps |
| `finetune --method lora`, 1 stage of 18 min | about 100 steps, compared with `top` at equal time |
| Accent test, up to 600 clips, 25 per speaker at most | about 35 min per model on one thread |
| Hallucination lab, 300 clips, 2 passes | about 35 min |
| Long-form, 30 min or more of EdAcc in order, 3 modes | 5 to 20 min per mode. **Over the 3-minute rule**, because sequential decoding can't be split without changing it |

- **Peak memory: 3.0 to 3.7 GB**, for training. Labs with one Whisper process need under 1 GB (estimate). At most 2 processes, under 4 GB in total. Training starts only with 6.7 GB available, checks before each stage, and saves often enough to stop and resume.
- **Quiet windows: 6 asked for.** Four for training, one for speed and streaming lag, one spare. Everything else runs in the background on one thread.
- Every timing says it was measured on 8 logical CPUs that share physical cores with other work.

## j. Risks and questions

Risks:

1. **Synthetic voices.** Kokoro reads names from espeak's English pronunciation rules. A real crew hears a real person say their own name. The results show machine-voiced names, and the deck says so.
2. **450 steps may not be enough** for the 15% target. A miss is reported as a miss.
3. **Few speakers.** Accent claims need several speakers per accent, and most have one or two. The deck shows N and claims only the overall change.
4. **Plain sentences only.** Leaving out overlapped speech makes EdAcc easier, so our WER can't be compared with the paper's 19.7%.
5. **EdAcc's own splits** may share speakers. The build checks, and drops any overlap from training.
6. **faster-whisper conversion** of the tuned model is untested with this `transformers`. The fallback is `generate`, with the baseline rerun the same way.
7. **Tuned weights come from CC BY-SA data.** They stay in `data/`, unpublished.

Questions:

1. May I install `Metaphone==0.6`?
2. Are about 2.2 GB of downloads approved, mostly EdAcc training speech?
3. A complete faster-whisper large-v3-turbo (1.6 GB) sits in the owner's `~/.cache/huggingface`. May I read it for one speed test on 5 clips? My advice is no: memory is tight, and `small.en` already ran slower than real time in P13.
4. Is 10,000 people with 20% absent patients right for the headline? Both are my choices.
5. Is it fine to fine-tune `base.en`, not `small`?
6. Are 6 quiet windows, and long-form runs of up to 20 minutes, acceptable?

## k. Build order

1. **M1.** Skeleton, `fetch`, names, roster, statistics.
2. **M2.** Matcher and its tests, with typed misspellings.
3. **M3.** Name lab, tuning on dev names, then the headline table once on test names. **The brief is answered here.**
4. **M4.** EdAcc splits, zero-shot baselines, encoder cache.
5. **M5.** Fine-tune, accent table, LibriSpeech check, LoRA comparison.
6. **M6.** Hallucination lab, long-form.
7. **M7.** Speed and streaming, in one window.
8. **M8.** Faults, demo, saved outputs, full tests.
9. **M9.** Deck, README, model card, `NOTICE.md`. Then I report the changed paths, and the orchestrator commits.

If time runs short, cut in this order: LoRA comparison, long-form modes, streaming. The name lab and matcher stay.
