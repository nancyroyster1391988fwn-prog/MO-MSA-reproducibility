"""Download official raw datasets and verify their recorded SHA-256 digests."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]

FILES = {
    "mathoverflow": {
        "url": "https://snap.stanford.edu/data/sx-mathoverflow.txt.gz",
        "path": "data/stackoverflow/sx-mathoverflow.txt.gz",
        "sha256": "cdc635fda76dab06ab02ca242563fa333bb83d096571342ef0326d85ff0c04da",
    },
    "askubuntu": {
        "url": "https://snap.stanford.edu/data/sx-askubuntu.txt.gz",
        "path": "data/heldout_communication/raw/sx-askubuntu.txt.gz",
        "sha256": "54af4be03bf77030e8894e445679c4e20614f0b82d68fc8cb49431f70e07a0f6",
    },
    "superuser": {
        "url": "https://snap.stanford.edu/data/sx-superuser.txt.gz",
        "path": "data/heldout_communication/raw/sx-superuser.txt.gz",
        "sha256": "35367fa1357d28ba92b06f75a2616cdf983e0c5b70b9560f36440e39648cc928",
    },
    "reddit": {
        "url": "https://snap.stanford.edu/data/soc-redditHyperlinks-body.tsv",
        "path": "data/heldout_communication/raw/soc-redditHyperlinks-body.tsv",
        "sha256": "9bbf57511dc0da7369c2e896d865b68f170136def4f223f4c9e9e10818f4bfb5",
    },
    "wikitalk": {
        "url": "https://snap.stanford.edu/data/wiki-talk-temporal.txt.gz",
        "path": "data/large_temporal/wiki-talk-temporal.txt.gz",
        "sha256": "2053b1f5bb3c46320f8e4da91aa6d7d79ec8d78e2c8cc99cede609c0c375f33e",
    },
    "stackoverflow-a2q": {
        "url": "https://snap.stanford.edu/data/sx-stackoverflow-a2q.txt.gz",
        "path": "data/large_temporal/sx-stackoverflow-a2q.txt.gz",
        "bytes": 164_703_302,
        # SNAP does not publish a digest on the dataset page.  The exact
        # digest is recorded by the preparation report after download.
        "sha256": None,
    },
}

GROUPS = {
    "mathoverflow": ["mathoverflow"],
    "communication": ["askubuntu", "superuser", "reddit"],
    "wikitalk": ["wikitalk"],
    "stackoverflow-a2q": ["stackoverflow-a2q"],
    "all": list(FILES),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(key: str, force: bool = False) -> None:
    spec = FILES[key]
    destination = ROOT / spec["path"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        actual = sha256(destination)
        size_ok = spec.get("bytes") is None or destination.stat().st_size == spec["bytes"]
        digest_ok = spec.get("sha256") is None or actual == spec["sha256"]
        if size_ok and digest_ok:
            print(f"verified existing {key}: {destination}")
            print(f"sha256: {actual}")
            return
        raise RuntimeError(
            f"existing file has wrong digest: {destination}\n"
            f"expected digest {spec.get('sha256')} and bytes {spec.get('bytes')}\n"
            f"actual digest   {actual} and bytes {destination.stat().st_size}\n"
            "use --force to replace it"
        )
    request = Request(spec["url"], headers={"User-Agent": "MO-MSA-reproducibility/0.1"})
    with tempfile.NamedTemporaryFile(delete=False, dir=destination.parent) as temp:
        temporary = Path(temp.name)
        with urlopen(request, timeout=120) as response:
            shutil.copyfileobj(response, temp, length=1024 * 1024)
    actual = sha256(temporary)
    if spec.get("bytes") is not None and temporary.stat().st_size != spec["bytes"]:
        actual_bytes = temporary.stat().st_size
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"size mismatch for {key}: {actual_bytes}")
    if spec.get("sha256") is not None and actual != spec["sha256"]:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"digest mismatch for {key}: {actual}")
    temporary.replace(destination)
    print(f"downloaded and verified {key}: {destination}")
    print(f"sha256: {actual}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(GROUPS), required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    for key in GROUPS[args.dataset]:
        download(key, args.force)


if __name__ == "__main__":
    main()

