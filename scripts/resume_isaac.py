from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import shutil
import subprocess
import sys

url = "https://downloads.isaacsim.nvidia.cn/isaac-sim-standalone-5.1.0-windows-x86_64.zip"
archive = Path("third_party/isaac-sim-5.1.0-win.zip")
parts = Path("third_party/isaac-download-parts")
parts.mkdir(exist_ok=True)
total = 7_891_980_103
start = archive.stat().st_size
width = 64 * 1024**2
ranges = [(left, min(left + width, total) - 1) for left in range(start, total, width)]


def get(bounds):
    left, right = bounds
    stem = parts / f"{left}-{right}"
    output = stem.with_suffix(".part")
    headers = stem.with_suffix(".txt")
    goal = right - left + 1
    if output.exists() and headers.exists():
        if f"bytes {left}-{right}/{total}" not in headers.read_text(encoding="latin-1"):
            output.write_bytes(b"")
    for attempt in range(4):
        size = output.stat().st_size if output.exists() else 0
        if size == goal:
            return output
        if size > goal:
            raise RuntimeError(f"Unexpected part length for {output}")
        offset = left + size
        tail = stem.with_suffix(".tail")
        tail_headers = stem.with_suffix(".headers")
        if tail.exists():
            tail.write_bytes(b"")
        subprocess.run(["curl.exe", "--fail", "--silent", "--show-error", "--connect-timeout", "16",
                        "--max-time", "105", "--range", f"{offset}-{right}", "--dump-header", str(tail_headers),
                        "--output", str(tail), url])
        if tail.exists() and tail_headers.exists() and 0 < tail.stat().st_size <= goal - size:
            if f"bytes {offset}-{right}/{total}" in tail_headers.read_text(encoding="latin-1"):
                headers.write_text(f"bytes {left}-{right}/{total}")
                with tail.open("rb") as src, output.open("ab") as dest:
                    shutil.copyfileobj(src, dest, length=4 * 1024**2)
                if output.stat().st_size == goal:
                    print(f"downloaded {left}-{right}", flush=True)
                    return output
    return None


if ranges:
    assembling = True
    with ThreadPoolExecutor(max_workers=12) as executor:
        for part in executor.map(get, ranges):
            if part is None:
                assembling = False
            if assembling:
                with part.open("rb") as src, archive.open("ab") as dest:
                    shutil.copyfileobj(src, dest, length=4 * 1024**2)
if archive.stat().st_size != total:
    sys.exit(f"Size incomplete: {archive.stat().st_size} / {total}")
