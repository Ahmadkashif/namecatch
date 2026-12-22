# Customer brief: P12 Whisper Lab (Namecatch)

From `learning/research_notes/project-customer-briefs.md`, written 22 Dec 2026 around the user's pick. Page: https://claude.ai/artifact/QxpTtjo35z6ZncwyL9KsLu

**Scope:** Small add-on

**Customer:** Ambulance billing firms and operators working self-pay runs

**Their pain:** "The crew spelled the patient's name by ear, so insurance discovery can't find a match."

**Evidence:** Sourced industry · fit inferred, has estimates. Vault entry `niches/ambulance-services/face-sheet-insurance-discovery/buy.md` in `~/Desktop/code/problem-discovery-index/problem-index/`.

## What changes in the build

- Add a name lab next to the hallucination and long-form tests.
- Feed Whisper unusual surnames, spoken whole and spelled letter by letter, with and without a names prompt.
- Add phonetic matching (Double Metaphone plus edit distance) against a mock eligibility roster, using the name and an approximate age.

## The demo you show

Take a crew note with a misspelled name and show the top 5 roster matches with their scores.

## The number that answers the pain

Top-1 and top-5 match rate on the mock roster, raw text against phonetic matching.

## Interview line

> When the name is wrong at the source, better transcription won't fix it; matching that forgives spelling will, and I measured both.

## Before saying it in public

- The vault doesn't say the names are dictated; that part is inferred.
- The 30% to 45% match rates are estimates.
- Fake roster only, with no real patient or insurance data.
