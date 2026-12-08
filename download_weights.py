"""Download and verify the model state dictionary from the GitHub release."""

from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
import hashlib
import shutil


BASE = "https://github.com/xiaochahu-xd/lodinext/releases/download/v1.0.0"
DIGEST = "e425a4e567b7133f33cbb97f5bad2e189004ad4970f175d59ba468f3c4f5dafd"
PARTS = 21


def download():
    target = Path(__file__).resolve().parent / "weights" / "lodinext.pth"
    target.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        pending = Path(stream.name)
    try:
        with pending.open("wb") as dst:
            for i in range(1, PARTS + 1):
                name = f"lodinext.pth.part{i:03d}"
                print(f"Downloading {name}", flush=True)
                with urlopen(f"{BASE}/{name}", timeout=180) as src:
                    shutil.copyfileobj(src, dst)
        h = hashlib.sha256()
        with pending.open("rb") as src:
            for block in iter(lambda: src.read(1024 * 1024), b""):
                h.update(block)
        if h.hexdigest() != DIGEST:
            raise ValueError("Checkpoint SHA-256 mismatch")
        pending.replace(target)
        print(f"Verified {target}")
    finally:
        pending.unlink(missing_ok=True)


if __name__ == "__main__":
    download()
