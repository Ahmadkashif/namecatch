# Whisper base.en, tuned on accented English

**Not published.** The weights stay in `data/` on the machine that made them. Don't use this model as it is: it loops on some clips.

- **Base model:** `openai/whisper-base.en`, Apache 2.0.
- **What changed:** the top 2 of 6 encoder layers and the whole decoder, 58.3 million of 72.6 million weights. The rest is frozen.
- **Training:** 450 steps of 8 clips on a CPU, learning rate 1e-5. Step 375 is kept, because it had the lowest loss on held-out speakers (0.73, from 1.11).
- **Data:** part of EdAcc (Sanabria et al., 2023), CC BY-SA 4.0. 1,489 clips, 52 speakers, 163 minutes. Six more speakers choose the step.
- **Test:** 461 clips from 28 speakers and 16 accents. No speaker is shared with training.

## Word error rate, %

| | Before | After |
|---|---|---|
| EdAcc test, all | 26.2 | 26.8 |
| EdAcc test, clips where no model loops | 26.1 | 23.3 |
| LibriSpeech test-clean, 200 clips | 4.2 | 4.4 |

## By accent

| Accent | Speakers | Clips | Words | Before | After |
|---|---|---|---|---|---|
| Bulgarian | 2 | 3 | 32 | 15.6 | 15.6 |
| Chinese | 1 | 23 | 402 | 23.6 | 25.9 |
| French | 1 | 11 | 224 | 17.0 | 12.9 |
| Indian English | 1 | 24 | 486 | 21.0 | 21.2 |
| Indonesian | 1 | 5 | 65 | 21.5 | 7.7 |
| Israeli | 1 | 18 | 375 | 20.5 | 14.1 |
| Italian | 1 | 13 | 173 | 27.8 | 28.3 |
| Jamaican English | 2 | 45 | 503 | 42.7 | 84.9 |
| Kenyan English | 2 | 43 | 744 | 31.2 | 29.2 |
| Mainstream US English | 3 | 46 | 714 | 22.6 | 22.3 |
| Nigerian English | 2 | 43 | 878 | 32.6 | 28.2 |
| Romanian | 1 | 11 | 284 | 22.9 | 19.0 |
| Scottish English | 2 | 41 | 697 | 21.4 | 20.8 |
| Southern British English | 1 | 25 | 442 | 9.5 | 7.2 |
| Spanish | 3 | 50 | 887 | 23.7 | 20.1 |
| Vietnamese | 4 | 60 | 847 | 34.6 | 31.4 |

Most accents have one or two speakers. Read a row as a check on those people, not on the accent.

## Known faults

- It repeats a phrase without end on 11 of 461 test clips. Whisper's own retry rule fixes few of them.
- It was tested on video-call talk and read speech only. It has heard no ambulance audio and no telephone audio.
- It was not trained on names.

Anyone who publishes these weights should credit EdAcc and check its share-alike terms.
