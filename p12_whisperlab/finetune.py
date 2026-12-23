"""Fine-tuning Whisper base.en on accented speech, cut down to fit a CPU.

What it is: the lower encoder layers are frozen, so their output is worked out
once per clip and stored. Each step then runs only the top encoder layers and
the decoder. `top` trains those layers whole, `lora` trains small add-on
matrices inside them, and `full` trains everything (for a GPU).

Why it exists in a voice agent: tuning on the callers you serve is the standard
answer to accent errors. This shows what it buys, and what it may cost on
speech the model already handled.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import time
from pathlib import Path

import numpy as np

from p12_whisperlab import CACHE_DIR, SAMPLE_RATE_HZ, STORE_DIR
from p12_whisperlab.console import heading, kv, print_table

BASE_DIR = STORE_DIR / "whisper-base.en"
RUN_DIR = STORE_DIR / "checkpoints"
FEATURE_DIR = CACHE_DIR / "encoder"         # about 1.5 MB per clip; delete once training is done
FROZEN_LAYERS = 4                           # of 6 in the encoder
FRAMES, WIDTH = 1_500, 512                  # 30 s of audio after the convolutions
WARMUP_STEPS, CLIP_NORM, WEIGHT_DECAY = 50, 1.0, 0.01
CHECK_EVERY = 75                            # steps between looks at the held-out speakers
DEV_BATCH = 8
FILLERS = re.compile(r"\b(?:UM|UH|HMM|MM|MHM|MMM)\b")     # the scorer ignores these, and Whisper leaves them out


def written_style(text: str) -> str:
    """EdAcc is ALL CAPS. Whisper writes sentences, so the targets do too."""
    words = " ".join(FILLERS.sub(" ", text).lower().split())
    words = re.sub(r"\bi\b", "I", words)
    return " " + words[:1].upper() + words[1:] + "."


def named_model(name: str) -> str:
    """base, small.en, or a tuned run by its name: the path or name `asr.load` understands."""
    if name in ("base", "base.en", "small.en", "tiny.en"):
        return "base.en" if name == "base" else name
    path = RUN_DIR / name / "ct2"
    if not path.exists():
        raise SystemExit(f"No tuned model '{name}'. Run: ./vl -m p12_whisperlab finetune --method {name}")
    return str(path)


def load_base():
    import transformers

    transformers.utils.logging.set_verbosity_error()
    transformers.utils.logging.disable_progress_bar()
    return transformers.WhisperForConditionalGeneration.from_pretrained(BASE_DIR, attn_implementation="sdpa")


def tokenizer():
    from transformers import WhisperTokenizer

    return WhisperTokenizer.from_pretrained(BASE_DIR)


def mel(path: str) -> np.ndarray:
    """The log-mel picture Whisper sees: 80 bands, padded to 30 s."""
    import whisper

    from p12_whisperlab.asr import read_audio

    return whisper.log_mel_spectrogram(whisper.pad_or_trim(read_audio(Path(path)))).numpy()


def as_tensor(layer_output):
    return layer_output[0] if isinstance(layer_output, tuple) else layer_output


# [S15] run the frozen part once per clip and keep its output
def build_cache(name: str, stop_at: float) -> bool:
    """Stores what goes into encoder layer 5 for every clip of a set. Returns True when finished."""
    import torch

    from p12_whisperlab.accents import load_set

    clips, target = load_set(name), FEATURE_DIR / f"{name}.npy"
    progress = target.with_suffix(".done")
    target.parent.mkdir(parents=True, exist_ok=True)
    done = int(progress.read_text()) if progress.exists() else 0
    store = np.lib.format.open_memmap(target, mode="r+" if done else "w+", dtype=np.float16,
                                      shape=(len(clips), FRAMES, WIDTH))
    encoder = load_base().model.encoder.eval()
    with torch.inference_mode():
        while done < len(clips) and time.monotonic() < stop_at:
            store[done] = lower_layers(encoder, torch.from_numpy(mel(clips[done].path))[None])[0].numpy()
            done += 1
            if done % 25 == 0 or done == len(clips):
                store.flush()
                progress.write_text(str(done))
    print(f"{name}: {done} of {len(clips)} clips stored", flush=True)
    return done == len(clips)


def lower_layers(encoder, features):
    import torch.nn.functional as F

    x = F.gelu(encoder.conv2(F.gelu(encoder.conv1(features)))).permute(0, 2, 1)
    x = x + encoder.embed_positions.weight
    for layer in encoder.layers[:FROZEN_LAYERS]:
        x = as_tensor(layer(x, attention_mask=None))
    return x


def upper_layers(encoder, x):
    for layer in encoder.layers[FROZEN_LAYERS:]:
        x = as_tensor(layer(x, attention_mask=None))
    return encoder.layer_norm(x)


def token_batch(texts: list[str], tok) -> tuple:
    """Decoder inputs and targets. The decoder sees the right words so far and guesses the next one."""
    import torch

    start = [tok.convert_tokens_to_ids("<|startoftranscript|>"), tok.convert_tokens_to_ids("<|notimestamps|>")]
    rows = [start + tok.encode(written_style(t), add_special_tokens=False) + [tok.eos_token_id] for t in texts]
    width = max(map(len, rows)) - 1
    inputs = torch.full((len(rows), width), tok.eos_token_id)
    targets = torch.full((len(rows), width), -100)          # -100 means "do not score"
    for i, row in enumerate(rows):
        inputs[i, :len(row) - 1] = torch.tensor(row[:-1])
        targets[i, 1:len(row) - 1] = torch.tensor(row[2:])  # nothing to learn at the start tokens
    return inputs, targets


def loss_of(model, batch, texts, tok, cached: bool):
    import torch.nn.functional as F

    encoder = model.model.encoder
    heard = upper_layers(encoder, batch if cached else lower_layers(encoder, batch))
    inputs, targets = token_batch(texts, tok)
    out = model.proj_out(model.model.decoder(input_ids=inputs, encoder_hidden_states=heard).last_hidden_state)
    return F.cross_entropy(out.flatten(0, 1), targets.flatten())


# [S17] what each method is allowed to change
def trainable(model, method: str, rank: int):
    """Returns (model, parameters to train)."""
    if method == "lora":
        from peft import LoraConfig, inject_adapter_in_model

        upper = "|".join(str(i) for i in range(FROZEN_LAYERS, len(model.model.encoder.layers)))
        where = rf"model\.(decoder\.layers\.\d+|encoder\.layers\.({upper}))\..*(q_proj|v_proj)"
        inject_adapter_in_model(LoraConfig(r=rank, lora_alpha=2 * rank, target_modules=where), model)
        for name, p in model.named_parameters():
            p.requires_grad = "lora_" in name
    elif method == "top":
        for p in model.model.encoder.parameters():
            p.requires_grad = False
        for part in (*model.model.encoder.layers[FROZEN_LAYERS:], model.model.encoder.layer_norm):
            for p in part.parameters():
                p.requires_grad = True
    model.model.encoder.embed_positions.weight.requires_grad = False
    return model, [p for p in model.parameters() if p.requires_grad]


def learning_rate(step: int, peak: float, total: int) -> float:
    """Up in a straight line, then down in a straight line."""
    return peak * min((step + 1) / WARMUP_STEPS, max(0.0, (total - step) / max(total - WARMUP_STEPS, 1)))


class Trainer:
    """A plain training loop that can stop and carry on. Hugging Face's trainer can't read our stored layers."""

    def __init__(self, args) -> None:
        import torch

        from p12_whisperlab.accents import load_set

        torch.manual_seed(args.seed)
        self.args, self.cached, self.tok = args, args.method != "full", tokenizer()
        self.dir = RUN_DIR / (args.name or args.method)
        self.model, self.params = trainable(load_base(), args.method, args.rank)
        self.optimizer = torch.optim.AdamW(self.params, lr=args.lr, weight_decay=WEIGHT_DECAY)
        self.sets = {n: load_set(n) for n in ("train", "dev")}
        self.store = {n: np.load(FEATURE_DIR / f"{n}.npy", mmap_mode="r") for n in self.sets} if self.cached else {}
        self.step, self.best, self.log = 0, math.inf, []
        self.resume()

    def batch(self, name: str, picks: list[int]):
        import torch

        clips = [self.sets[name][i] for i in picks]
        if self.cached:
            x = torch.from_numpy(np.stack([self.store[name][i] for i in picks]).astype(np.float32))
        else:
            x = torch.from_numpy(np.stack([mel(c.path) for c in clips]))
        return x, [c.text for c in clips]

    def picks(self, step: int) -> list[int]:
        """The clips for one step: shuffled passes over the set, the same on every run."""
        count, size = len(self.sets["train"]), self.args.batch
        per_pass = count // size
        order = list(range(count))
        random.Random(f"{self.args.seed}-{step // per_pass}").shuffle(order)
        at = step % per_pass * size
        return order[at:at + size]

    def dev_loss(self) -> float:
        import torch

        self.model.eval()
        with torch.inference_mode():
            starts = range(0, len(self.sets["dev"]), DEV_BATCH)
            losses = [float(loss_of(self.model, *self.batch("dev", list(range(s, min(s + DEV_BATCH, len(self.sets["dev"]))))),
                                    self.tok, self.cached)) for s in starts]
        self.model.train()
        return float(np.mean(losses))

    def train_step(self) -> float:
        import torch

        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate(self.step, self.args.lr, self.args.steps)
        loss = loss_of(self.model, *self.batch("train", self.picks(self.step)), self.tok, self.cached)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, CLIP_NORM)
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.step += 1
        return float(loss)

    def tuned(self) -> dict:
        return {n: p.detach() for n, p in self.model.named_parameters() if p.requires_grad}

    def save(self, file: str, state: dict) -> None:
        import torch

        self.dir.mkdir(parents=True, exist_ok=True)
        torch.save(state, self.dir / f"{file}.part")
        os.replace(self.dir / f"{file}.part", self.dir / file)

    def check(self) -> None:
        """Look at the held-out speakers, and keep the best step seen so far."""
        value = self.dev_loss()
        self.log.append({"step": self.step, "dev_loss": value})
        print(f"step {self.step:4d}   held-out loss {value:.4f}", flush=True)
        if value < self.best:
            self.best = value
            self.save("best.pt", {"step": self.step, "weights": self.tuned()})

    def checkpoint(self) -> None:
        self.save("last.pt", {"step": self.step, "best": self.best, "log": self.log, "weights": self.tuned(),
                              "optimizer": self.optimizer.state_dict()})
        (self.dir / "log.json").write_text(json.dumps(self.log))

    def resume(self) -> None:
        import torch

        if (self.dir / "last.pt").exists():
            state = torch.load(self.dir / "last.pt", weights_only=True)
            self.model.load_state_dict(state["weights"], strict=False)
            self.optimizer.load_state_dict(state["optimizer"])
            self.step, self.best, self.log = state["step"], state["best"], state["log"]

    def run(self) -> bool:
        """Trains until the step or time limit. Returns True when every step is done."""
        stop_at, recent, began, first = time.monotonic() + 60 * self.args.max_minutes, [], time.monotonic(), self.step
        self.model.train()
        if not self.log:
            self.check()
        while self.step < self.args.steps and time.monotonic() < stop_at:
            recent.append(self.train_step())
            if self.step % CHECK_EVERY == 0 or self.step == self.args.steps:
                self.log.append({"step": self.step, "train_loss": float(np.mean(recent[-CHECK_EVERY:]))})
                self.check()
                self.checkpoint()
        self.checkpoint()
        kv("steps this time", self.step - first)
        kv("seconds per step, checks included", (time.monotonic() - began) / max(self.step - first, 1), "s")
        return self.step >= self.args.steps


def export(name: str) -> None:
    """The best step as a normal model folder, converted for faster-whisper."""
    import torch
    from ctranslate2.converters import TransformersConverter

    method = "lora" if name.startswith("lora") else "top"
    model, _ = trainable(load_base(), method, lora_rank(name))
    state = torch.load(RUN_DIR / name / "best.pt", weights_only=True)
    model.load_state_dict(state["weights"], strict=False)
    if method == "lora":
        merge_lora(model)
    convert(model, RUN_DIR / name)
    kv("exported step", state["step"])


def lora_rank(name: str) -> int:
    import torch

    if not name.startswith("lora"):
        return 0
    weights = torch.load(RUN_DIR / name / "best.pt", weights_only=True)["weights"]
    return next(w.shape[0] for n, w in weights.items() if "lora_A" in n)


def merge_lora(model) -> None:
    """Adds each pair of small matrices into the big one, so the tuned model runs at normal speed."""
    from peft.tuners.lora import LoraLayer

    for parent in list(model.modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, LoraLayer):
                child.merge()
                setattr(parent, child_name, child.get_base_layer())


def convert(model, folder: Path) -> None:
    import shutil

    from ctranslate2.converters import TransformersConverter

    whole = folder / "hf"
    model.save_pretrained(whole)
    for file in BASE_DIR.iterdir():
        if file.name not in ("model.safetensors", "config.json", "generation_config.json"):
            shutil.copy(file, whole / file.name)
    TransformersConverter(str(whole), copy_files=["tokenizer.json", "preprocessor_config.json"]).convert(
        str(folder / "ct2"), quantization="float16", force=True)


def run_finetune(args) -> None:
    import torch

    torch.set_num_threads(args.threads)
    if args.cache:
        stop_at = time.monotonic() + args.max_seconds
        if not all(build_cache(name, stop_at) for name in ("dev", "train")):
            raise SystemExit(3)
        return
    name = args.name or args.method
    if args.export:
        export(name)
        return
    heading(f"Fine-tuning base.en, method {args.method}")
    trainer = Trainer(args)
    count = sum(p.numel() for p in trainer.params)
    kv("weights that change", f"{count:,} of {sum(p.numel() for p in trainer.model.parameters()):,}")
    kv("starting at step", trainer.step)
    finished = trainer.run()
    print_table(["step", "held-out loss"], [(r["step"], f"{r['dev_loss']:.4f}") for r in trainer.log if "dev_loss" in r])
    kv("finished", "yes" if finished else "no, run the same command to carry on")
