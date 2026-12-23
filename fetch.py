"""Fetch the public 2022 release at one pinned commit, checking every file."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

REVISION = "e96ceb622317930741913ecf3c31604a00aa44a6"
BASE = f"https://raw.githubusercontent.com/sigmorphon/2022InflectionST/{REVISION}/"
DATA = Path("data")


def remote(name):
    if name.startswith("predictions_"):
        return name.replace("_", "/", 3)
    return "part1/surprise_languages/" + name


def verify(download=False):
    DATA.mkdir(exist_ok=True)
    for name, expected in json.loads(Path("checksums.json").read_text()).items():
        file = DATA / name
        if file.exists():
            payload = file.read_bytes()
        elif download:
            with urlopen(BASE + remote(name), timeout=90) as response:
                payload = response.read()
        else:
            raise FileNotFoundError(f"{file}: run python fetch.py")
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"Wrong SHA-256 for {file}")
        if not file.exists():
            file.write_bytes(payload)


if __name__ == "__main__":
    verify(download=True)
    print("All source files verified.")
