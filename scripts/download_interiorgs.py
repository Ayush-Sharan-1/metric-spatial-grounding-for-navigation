"""Download InteriorGS (gated, non-commercial; https://huggingface.co/datasets/spatialverse/InteriorGS).

    conda run -n msg-nav python scripts/download_interiorgs.py [--scenes 0001_839920,0002_839955]

Needs a Hugging Face login whose account has accepted the dataset's terms. Destination:
$INTERIORGS_ROOT, default ~/datasets/interiorgs.

The Hub allows 1,000 API requests per 5 minutes, and the dataset has 5,003 files, so this
downloads file by file at a paced rate and waits out rate limits. (``snapshot_download``
is not used: when rate-limited it returns the partial folder as if complete.) The file list
with sizes is kept in ``<root>/.manifest.json``; a file counts as present only if its size
matches. Rerunning resumes. Exits non-zero unless every requested file is present.
"""

import argparse
import json
import os
import sys
import time
from collections import deque

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

from huggingface_hub import HfApi, hf_hub_download  # noqa: E402
from huggingface_hub.utils import HfHubHTTPError  # noqa: E402

from msg_data.interiorgs.scene import INTERIORGS_ROOT, REPO_ID  # noqa: E402


def manifest(root, refresh: bool) -> dict:
    path = root / ".manifest.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    files = {f.path: f.size for f in HfApi().list_repo_tree(REPO_ID, repo_type="dataset", recursive=True)
             if getattr(f, "size", None) is not None}
    root.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(files, indent=0, sort_keys=True))
    return files


def present(root, name, size) -> bool:
    p = root / name
    return p.is_file() and p.stat().st_size == size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default="", help="comma-separated scene ids (default: all)")
    ap.add_argument("--per-5min", type=int, default=400, help="file requests per 5 minutes")
    ap.add_argument("--refresh-manifest", action="store_true")
    args = ap.parse_args()
    root = INTERIORGS_ROOT
    files = manifest(root, args.refresh_manifest)
    wanted = {s for s in args.scenes.split(",") if s}
    todo = sorted(n for n, s in files.items()
                  if (not wanted or n.split("/")[0] in wanted) and not present(root, n, s))
    total = sum(1 for n in files if not wanted or n.split("/")[0] in wanted)
    print(f"{total - len(todo)} of {total} files present; downloading {len(todo)}", flush=True)
    recent = deque()
    t0 = time.time()
    for i, name in enumerate(todo, 1):
        while True:
            now = time.time()
            while recent and now - recent[0] > 300:
                recent.popleft()
            if len(recent) >= args.per_5min:
                time.sleep(301 - (now - recent[0]))
                continue
            recent.append(now)
            try:
                hf_hub_download(REPO_ID, name, repo_type="dataset", local_dir=str(root))
                break
            except HfHubHTTPError as e:
                if e.response is not None and e.response.status_code == 429:
                    print(f"rate limited at {name}; waiting 5 min", flush=True)
                    time.sleep(300)
                    recent.clear()
                    continue
                raise
        if i % 100 == 0 or i == len(todo):
            print(f"{i}/{len(todo)} files, {(time.time() - t0) / 60:.0f} min", flush=True)
    missing = [n for n in files if (not wanted or n.split("/")[0] in wanted) and not present(root, n, files[n])]
    if missing:
        sys.exit(f"{len(missing)} files missing or the wrong size, e.g. {missing[:3]}")
    print(f"complete: {total} files in {root}", flush=True)


if __name__ == "__main__":
    main()
