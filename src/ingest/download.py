"""Download and extract Cricsheet ball-by-ball JSON.

Usage (from the project root):
    python -m src.ingest.download --comp ipl
    python -m src.ingest.download --comp ipl t20i

Re-running this always fetches the latest zip, so it doubles as the "update with new
matches" step. After downloading, run the parser to rebuild the clean tables.
"""
import argparse
import shutil
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

from src.config import COMPETITIONS, CRICSHEET_BASE_URL, RAW_DIR


def download_file(url: str, dest: Path) -> None:
    """Stream a file to disk with a progress bar (avoids loading it all into memory)."""
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            for chunk in r.iter_content(chunk_size=1 << 16):
                f.write(chunk)
                bar.update(len(chunk))
        tmp.replace(dest)  # only replace the old zip once the download fully succeeded


def extract_json(zip_path: Path, out_dir: Path) -> int:
    """Extract only the match .json files (skip README etc). Returns number of matches."""
    if out_dir.exists():
        shutil.rmtree(out_dir)  # fresh extract so removed/corrected matches don't linger
    out_dir.mkdir(parents=True)
    n = 0
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            name = Path(member.filename).name  # flatten paths, guards against "../" tricks
            if not name.endswith(".json"):
                continue
            with zf.open(member) as src, open(out_dir / name, "wb") as dst:
                shutil.copyfileobj(src, dst)
            n += 1
    return n


def download_competition(comp: str) -> Path:
    zip_name = COMPETITIONS[comp]
    zip_path = RAW_DIR / zip_name
    download_file(CRICSHEET_BASE_URL + zip_name, zip_path)
    out_dir = RAW_DIR / comp
    n = extract_json(zip_path, out_dir)
    print(f"[{comp}] extracted {n} match files -> {out_dir}")
    return out_dir


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--comp", nargs="+", default=["ipl"], choices=sorted(COMPETITIONS))
    args = p.parse_args()
    for comp in args.comp:
        download_competition(comp)


if __name__ == "__main__":
    main()
