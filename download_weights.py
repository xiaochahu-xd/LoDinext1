"""Download and verify the model state dictionary from the GitHub release."""

from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
import hashlib
import shutil


BASE = "https://github.com/xiaochahu-xd/lodinext/releases/download/v1.0.0"
DIGEST = "0b9934e447a8697b96594602695db4eaca59e76509ad6db2f3e9d7e4cc9c19343f38a60cfd696552045e9b5e2fd32c5f9d5cdf76313133cd822e285ec9bb55ee"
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
        h = hashlib.blake2b()
        with pending.open("rb") as src:
            for block in iter(lambda: src.read(1024 * 1024), b""):
                h.update(block)
        if h.hexdigest() != DIGEST:
            raise ValueError("Incomplete or invalid checkpoint")
        pending.replace(target)
        print(f"Verified {target}")
    finally:
        pending.unlink(missing_ok=True)


if __name__ == "__main__":
    download()
