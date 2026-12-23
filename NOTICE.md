# Third-party material

The code and docs in this repo are MIT-licensed (see `LICENSE`). Models and datasets are downloaded at build time and are never committed. No audio is committed to this repo.

## Committed files that contain third-party material

| File | What it is | Source and licence |
|---|---|---|
| `p12_whisperlab/names.py` | 170 surnames from the 1990 lists | US Census Bureau, public domain |
| `p12_whisperlab/outputs/*.txt` | Scores, short machine transcripts, and names from the 1990 lists | US Census Bureau, public domain. LibriSpeech (Panayotov et al., openslr.org/12), CC BY 4.0. EdAcc (Sanabria et al., 2023), CC BY-SA 4.0: scores, and a few looping phrases Whisper wrote from it |

Every person on the roster is invented. First names and surnames are drawn at random from the census lists, so a match with a real person is chance.

ESC-50 is non-commercial. The outputs give its scores only, and none of the text Whisper made up from it.

## Used but not committed

| Item | Licence |
|---|---|
| EdAcc, the Edinburgh International Accents of English Corpus (Sanabria et al., 2023) | CC BY-SA 4.0 |
| LibriSpeech test-clean | CC BY 4.0 |
| DEMAND noise (J. Thiemann, N. Ito, E. Vincent, zenodo.org/records/1227121) | CC BY-SA 3.0 as the stricter of the two licences its pages name |
| ESC-50 (K. J. Piczak) | CC BY-NC 3.0. Scores only |
| `openai/whisper-base.en` | Apache 2.0 |
| faster-whisper `tiny.en`, `base.en`, `small.en` | MIT |
| Kokoro-82M (ONNX export) and its voices | Apache 2.0 |
| espeak-ng, loaded as a library | GPL-3.0 |
| Silero VAD | MIT |
| `Metaphone` 0.6 | BSD |

The tuned Whisper weights were trained on EdAcc. They stay in `data/` and are not published here. Anyone who publishes them should credit EdAcc and check its share-alike terms.

## Telemetry in onnxruntime

The shared environment has onnxruntime 1.31.1, which includes a client for Microsoft's telemetry collector and keeps a device ID and an event queue in `~/.cache/Microsoft/DeveloperTools/.onnxruntime/`. `./vl` sets `ORT_DISABLE_TELEMETRY=1`, so any run here that loads onnxruntime, directly or through another library, leaves it off. In a test with a fresh cache folder, that setting stopped it writing either file. Runs made before 24 December 2026 did not have it set.
