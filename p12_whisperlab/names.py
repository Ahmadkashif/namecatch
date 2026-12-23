"""Names: the US Census lists, the test surnames, and names that don't sound the way they are spelled.

Why it exists in a voice agent: a name test is only fair if the names were
picked before anyone saw a result. Everything here is drawn by seed or written
by hand first. Test names are never used for tuning.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from functools import lru_cache

from p12_whisperlab import STORE_DIR

CENSUS_DIR = STORE_DIR / "census"
SPLIT_SEED = 12
# Surname rank bands: rank 1 is Smith.
BANDS = {"common": (1, 500), "middle": (2_000, 10_000), "rare": (20_000, 80_000)}
PER_BAND = 50
DEV_SHARE = 1 / 3
MIN_LETTERS = 3

# [S6] Surnames whose usual sound breaks English spelling rules, with the sounds Kokoro is told to say.
# Written by hand on 23 Dec 2026, before any result. They are one common English-speaking
# pronunciation each, not the only one, and were not checked by a speaker of the name's language.
IRREGULAR = {
    "Nguyen": "wˈɪn", "Szymanski": "ʃɪmˈænski", "Featherstonehaugh": "fˈænʃˌɔ", "Cholmondeley": "ʧˈʌmli",
    "Beauchamp": "bˈiʧəm", "Mainwaring": "mˈænəɹɪŋ", "Marjoribanks": "mˈɑɹʧbæŋks", "Dalziel": "diˈɛl",
    "Colquhoun": "kəhˈun", "Xiong": "ʃˈɔŋ", "Hsieh": "ʃjˈA", "Przybylski": "pʃɪbˈɪlski",
    "Wojciechowski": "vˌYʧəhˈɔfski", "Krzyzewski": "ʃəʃˈɛfski", "Huynh": "hwˈɪn", "Zhao": "ʤˈW",
    "Jimenez": "himˈɛnɛz", "Thibodeaux": "tˈɪbədˌO", "Hebert": "ˈAbɛɹ", "Geoghegan": "ɡˈAɡən",
}


@dataclass(frozen=True)
class NameList:
    names: tuple[str, ...]          # most common first
    weights: tuple[float, ...]      # percent of people


@lru_cache(maxsize=None)
def census(which: str) -> NameList:
    """which: all.last, female.first or male.first. Columns: name, percent, running percent, rank."""
    path = CENSUS_DIR / f"dist.{which}"
    if not path.exists():
        raise SystemExit("Name lists are missing. Run: ./vl -m p12_whisperlab fetch --what census")
    rows = [line.split() for line in path.read_text().splitlines() if line.strip()]
    # The smallest share printed in the file is 0.000, so give those names half of its last digit.
    return NameList(tuple(r[0].title() for r in rows), tuple(max(float(r[1]), 0.0005) for r in rows))


@lru_cache(maxsize=1)
def split_surnames() -> dict[str, dict[str, str]]:
    """{'dev': {surname: band}, 'test': {...}}. Drawn once by seed, irregular names kept out."""
    rng, listed = random.Random(SPLIT_SEED), census("all.last").names
    out: dict[str, dict[str, str]] = {"dev": {}, "test": {}}
    for band, (first, last) in BANDS.items():
        pool = [n for n in listed[first - 1:last] if len(n) >= MIN_LETTERS and n not in IRREGULAR]
        picked = rng.sample(pool, PER_BAND)
        cut = round(PER_BAND * DEV_SHARE)
        out["dev"].update({n: band for n in picked[:cut]})
        out["test"].update({n: band for n in picked[cut:]})
    return out


def surnames(split: str) -> dict[str, str]:
    """dev, test or irregular, as {surname: band}."""
    return {n: "irregular" for n in IRREGULAR} if split == "irregular" else split_surnames()[split]
