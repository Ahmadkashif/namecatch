"""Downloads: prints each item's size and licence first, then fetches it into data/.

Why it exists: licences decide what may be published, and "the same data" must
stay the same. Hugging Face files are pinned to a revision. No account is used.
"""
from __future__ import annotations

import io
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from p12_whisperlab import DATA_DIR, STORE_DIR
from p12_whisperlab.console import heading, kv, print_table

HF = "https://huggingface.co"
CLIENT_NAME = "dataset-fetch/1.0"
CENSUS = "https://www2.census.gov/topics/genealogy/1990surnames"
WHISPER = f"{HF}/openai/whisper-base.en/resolve/911407f4214e0e1d82085af863093ec0b66f9cd6"
EDACC = f"{HF}/datasets/edinburghcstr/edacc/resolve/d9ae7bd344f0562b766ec93ee5ce8f2f9568ce66/data"
WHISPER_FILES = ("config.json", "generation_config.json", "model.safetensors", "preprocessor_config.json",
                 "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "normalizer.json",
                 "added_tokens.json", "special_tokens_map.json")
VALIDATION_PARTS = ("validation-00000-of-00006-17ec18f4d1c3d587", "validation-00001-of-00006-6f3978e4f6163671",
                    "validation-00002-of-00006-5a1d86079a8c9228", "validation-00003-of-00006-b26008b096562d41",
                    "validation-00004-of-00006-8cad96ca1a653334", "validation-00005-of-00006-976f2f011d30d486")
TEST_PARTS = ("test-00000-of-00010-f0aceb1ca4406ff1", "test-00001-of-00010-856b016d9d438ff3",
              "test-00002-of-00010-2b021baedb4deb8a", "test-00003-of-00010-4de275e704375a02",
              "test-00004-of-00010-806407c9bc68112a", "test-00005-of-00010-9c97c4c4c8d01f82",
              "test-00006-of-00010-cc4648d0f66f65a4", "test-00007-of-00010-ea5ed4464ecff3c9",
              "test-00008-of-00010-d1aa19b51ad423da", "test-00009-of-00010-648ce5002d124496")
P13_EDACC = DATA_DIR / "p13_telephony/edacc"
TRAIN_GROUPS_PER_PART = 7
TEST_GROUPS_PER_PART = 2


@dataclass(frozen=True)
class Item:
    what: str
    size_mb: int        # about
    licence: str


ITEMS = {
    "census": Item("1990 US Census surnames and first names", 5, "US government work, public domain"),
    "whisper": Item("openai/whisper-base.en, trainable format", 293, "Apache 2.0"),
    "edacc-train": Item("EdAcc validation split, slices, for training", 1_600, "CC BY-SA 4.0"),
    "edacc-test": Item("EdAcc test split, slices from all ten files", 420, "CC BY-SA 4.0"),
}
BORROWED = {     # read-only files that other builds downloaded
    "faster-whisper base.en (P16)": DATA_DIR / "p16_models/whisper-base.en",
    "faster-whisper tiny.en (P16)": DATA_DIR / "p16_models/whisper-tiny.en",
    "faster-whisper small.en (P13)": DATA_DIR / "p13_telephony/models/small.en",
    "openai-whisper base.en (P14)": DATA_DIR / "p14_models/whisper/base.en.pt",
    "Kokoro model (P5)": DATA_DIR / "kokoro_onnx/onnx/model.onnx",
    "Kokoro voices (P13)": DATA_DIR / "p13_telephony/voices",
    "LibriSpeech test-clean (P14)": DATA_DIR / "LibriSpeech/test-clean",
    "EdAcc test slices (P13)": P13_EDACC,
    "DEMAND noise (P13)": DATA_DIR / "p13_telephony/noise",
    "ESC-50": DATA_DIR / "esc50",
}


class RemoteFile(io.RawIOBase):
    """Just enough of a file for pyarrow to read slices of a large file over HTTP."""

    def __init__(self, address: str) -> None:
        self.address, self.at = address, 0
        with self._open("bytes=0-0") as answer:
            self.size = int(answer.headers["Content-Range"].split("/")[1])

    def _open(self, span: str):
        headers = {"User-Agent": CLIENT_NAME, "Range": span}
        return urllib.request.urlopen(urllib.request.Request(self.address, headers=headers), timeout=120)

    def seek(self, offset: int, whence: int = 0) -> int:
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def tell(self) -> int:
        return self.at

    def read(self, count: int = -1) -> bytes:
        end = self.size if count < 0 else min(self.size, self.at + count)
        if end <= self.at:
            return b""
        with self._open(f"bytes={self.at}-{end - 1}") as answer:
            data = answer.read()
        self.at += len(data)
        return data

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True


def save_whole(address: str, path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    request = urllib.request.Request(address, headers={"User-Agent": CLIENT_NAME})
    with urllib.request.urlopen(request, timeout=120) as reply, part.open("wb") as out:
        while block := reply.read(1 << 20):
            out.write(block)
    part.rename(path)


def spread(total: int, wanted: int) -> list[int]:
    """Evenly spaced slice numbers, so the slices cover different conversations."""
    if total <= wanted:
        return list(range(total))
    return sorted({round(i * (total - 1) / (wanted - 1)) for i in range(wanted)})


def already_here(part: str, group: int) -> bool:
    """P13 stored the first slice of eight test files. Those are read from there."""
    return group == 0 and (P13_EDACC / f"part-{part.split('-')[1]}.parquet").exists() and part.startswith("test")


def save_slices(part: str, wanted: int, folder: Path) -> None:
    """Reads a few row groups of 100 clips each instead of the whole 250 to 790 MB file."""
    import pyarrow.parquet as parquet

    folder.mkdir(parents=True, exist_ok=True)
    source = parquet.ParquetFile(RemoteFile(f"{EDACC}/{part}.parquet"))
    for group in spread(source.metadata.num_row_groups, wanted):
        path = folder / f"{part[:part.index('-of-')]}-g{group:02d}.parquet"
        if not path.exists() and not already_here(part, group):
            half = path.with_suffix(".part")
            parquet.write_table(source.read_row_group(group), half, compression="none")
            half.rename(path)
            print(f"  {path.name}  {path.stat().st_size / 1e6:.0f} MB", flush=True)


def fetch_one(name: str) -> None:
    if name == "census":
        for which in ("all.last", "female.first", "male.first"):
            save_whole(f"{CENSUS}/dist.{which}", STORE_DIR / "census" / f"dist.{which}")
    elif name == "whisper":
        for filename in WHISPER_FILES:
            save_whole(f"{WHISPER}/{filename}", STORE_DIR / "whisper-base.en" / filename)
    else:
        train = name == "edacc-train"
        for part in VALIDATION_PARTS if train else TEST_PARTS:
            save_slices(part, TRAIN_GROUPS_PER_PART if train else TEST_GROUPS_PER_PART, STORE_DIR / name)


def run_fetch(args) -> None:
    names = args.what or list(ITEMS)
    heading("Downloads: size and licence")
    print_table(["item", "what", "about MB", "licence"],
                [(n, ITEMS[n].what, ITEMS[n].size_mb, ITEMS[n].licence) for n in names])
    heading("Read from other builds")
    print_table(["item", "found"], [(k, "yes" if p.exists() else "MISSING") for k, p in BORROWED.items()])
    if args.list:
        return
    for name in names:
        fetch_one(name)
        kv("ready", name)
