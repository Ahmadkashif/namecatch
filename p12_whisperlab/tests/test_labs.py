"""Labs: splits, streaming, loops, gates and training maths, without loading a speech model."""
import numpy as np
import pytest

from p12_whisperlab import CACHE_DIR, STORE_DIR
from p12_whisperlab.accents import choose, load_set
from p12_whisperlab.finetune import WARMUP_STEPS, learning_rate, token_batch, tokenizer, written_style
from p12_whisperlab.hallucinate import Sound, build_bag, passes, sounds
from p12_whisperlab.longform import compare, loops
from p12_whisperlab.pseudo_stream import Agreement, Word
from p12_whisperlab.stats import interval, word_errors


def words(text: str) -> list[Word]:
    return [Word(w, i, i + 0.5) for i, w in enumerate(text.split())]


def test_agreement_commits_only_what_two_runs_share():
    state = Agreement(2)
    assert state.add(words("the patient is")) == []
    assert [w.text for w in state.add(words("the patient was here"))] == ["the", "patient"]


def test_agreement_never_takes_a_word_back():
    state, seen = Agreement(2), []
    for guess in ("a b", "a b c", "x y c d", "x y c d e"):
        state.add(words(guess))
        texts = [w.text for w in state.committed]
        assert texts[:len(seen)] == seen
        seen = texts
    state.finish()
    assert [w.text for w in state.committed] == ["a", "b", "c", "d", "e"]


def test_loops_are_found_and_normal_speech_is_not():
    assert len(loops("so I went to the to the to the to the to the shop")) == 1
    assert loops("yeah yeah yeah yeah yeah", "yeah yeah yeah yeah right") == []
    assert loops("it was very very good and I liked it") == []


def test_longform_compare_finds_late_timestamps():
    truth = [(0.0, 2.0, "one lamp here now"), (400.0, 402.0, "another lamp there now")]
    late = [(a + 3, b + 3, t) for a, b, t in truth]
    result = compare(truth, late)
    assert result["wer"] == 0 and result["blocks"][0]["shift"] == pytest.approx(3) and len(result["blocks"]) == 2


def test_word_errors_and_interval():
    assert word_errors("the patient is here", "the patient was") == (2, 4)
    mean, low, high = interval([1, 1, 0, 0], ["a", "a", "b", "b"])
    assert (mean, low, high) == (0.5, 0.0, 1.0)


def test_learning_rate_rises_then_falls():
    rates = [learning_rate(s, 1.0, 450) for s in range(450)]
    assert max(rates) == rates[WARMUP_STEPS - 1] and rates[-1] < 0.01


def test_targets_are_the_next_word_pieces():
    tok = tokenizer()
    inputs, targets = token_batch(["UM I KNOW", "HELLO THERE MY FRIEND"], tok)
    kept = [int(t) for t in targets[0] if t != -100]
    assert tok.decode(kept) == " I know.<|endoftext|>"
    at = [i for i, t in enumerate(targets[0]) if t != -100]
    assert [int(inputs[0][i + 1]) for i in at[:-1]] == kept[:-1]


def test_written_style():
    assert written_style("UH I THINK I'M FINE UM") == " I think I'm fine."


def test_quiet_sounds_are_seeded_and_split_in_half():
    first, again = sounds(0, ("silence", "generated")), sounds(0, ("silence", "generated"))
    assert all(np.array_equal(a.audio, b.audio) for a, b in zip(first, again))
    assert sum(s.half for s in first) == len(first) / 2


def test_bag_uses_the_first_half_only_and_blocks_its_lines():
    def answer(text, no_speech=0.1, logprob=-0.2):
        return {"text": text, "segments": [{"no_speech": no_speech, "logprob": logprob}]}
    zero = np.zeros(16_000, dtype=np.float32)
    bag = build_bag([(Sound("silence", "", zero, 0), answer("Thank you.")), (Sound("silence", "", zero, 1), answer("Bye."))])
    assert set(bag) == {"thank you"}
    assert not passes(answer("Thank you!"), zero, "bag", set(bag))
    assert passes(answer("Bye."), zero, "bag", set(bag))
    assert not passes(answer("Bye.", 0.9, -1.5), zero, "thresholds", set())
    assert not passes(answer("Bye."), zero, "vad", set())


@pytest.mark.skipif(not (CACHE_DIR / "edacc/test/manifest.json").exists(), reason="EdAcc sets not prepared")
def test_no_speaker_is_in_two_sets():
    train, dev, test = ({c.speaker for c in load_set(n)} for n in ("train", "dev", "test"))
    assert not train & dev and not (train | dev) & test


@pytest.mark.skipif(not (STORE_DIR / "edacc-test").exists(), reason="EdAcc not downloaded")
def test_the_split_is_seeded():
    pick = [[(p.name, n) for p, n, _ in choose("test")["test"]] for _ in range(2)]
    assert pick[0] == pick[1]


def test_british_and_american_voices_say_names_in_their_own_accent():
    from p12_whisperlab.speak import note_sounds
    assert note_sounds("Maria", "Harvey", 70, "whole", "bf_emma") != note_sounds("Maria", "Harvey", 70, "whole", "af_heart")


def test_streaming_drops_a_loop_unless_told_to_keep_it(monkeypatch):
    from types import SimpleNamespace as Fake

    from p12_whisperlab import pseudo_stream

    word = Fake(word=" the", start=0.0, end=0.2)
    segments = [Fake(compression_ratio=1.2, words=[word]), Fake(compression_ratio=9.0, words=[word] * 50)]
    monkeypatch.setattr(pseudo_stream, "load", lambda *a: Fake(transcribe=lambda *a, **k: (segments, None)))
    kept, dropped = pseudo_stream.hear(None, 0.0, "base.en", 1, "")
    assert (len(kept), dropped) == (1, 1)
    kept, dropped = pseudo_stream.hear(None, 0.0, "base.en", 1, "", loop_guard=False)
    assert (len(kept), dropped) == (51, 0)
