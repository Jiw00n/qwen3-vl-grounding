#!/usr/bin/env python3
"""Download the GroundCUA dataset at a pinned revision.

`snapshot_download` crashes with this venv's huggingface_hub/tqdm combination
(thread_map -> _min_map_len on a length-less generator), and anonymous
downloads get rate limited on this host, so fetch file-by-file with our own
pool and backoff instead.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = "ServiceNow/GroundCUA"
REVISION = "5d6845b0116029d46ec762e734701c5b8ce207c3"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", required=True)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-retries", type=int, default=8)
    ap.add_argument("--list-only", action="store_true")
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download, list_repo_files

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    print(f"[list] {REPO}@{args.revision[:12]} ...", flush=True)
    files = sorted(list_repo_files(REPO, repo_type="dataset", revision=args.revision))
    print(f"[list] {len(files):,} files in repo", flush=True)
    if args.list_only:
        return 0

    pending = [f for f in files if not (dest / f).exists()]
    print(f"[plan] {len(files) - len(pending):,} present, {len(pending):,} to fetch", flush=True)
    if not pending:
        print("[done] nothing to do", flush=True)
        return 0

    done = 0
    failed: list[str] = []
    lock = threading.Lock()
    start = time.time()

    def fetch(name: str):
        nonlocal done
        for attempt in range(args.max_retries):
            try:
                hf_hub_download(
                    REPO,
                    name,
                    repo_type="dataset",
                    revision=args.revision,
                    local_dir=str(dest),
                )
                with lock:
                    done += 1
                    if done % 500 == 0 or done == len(pending):
                        rate = done / max(time.time() - start, 1e-6)
                        eta = (len(pending) - done) / rate if rate > 0 else 0
                        print(
                            f"[progress] {done:,}/{len(pending):,} "
                            f"({rate:.1f} files/s, eta {eta/60:.0f} min)",
                            flush=True,
                        )
                return None
            except Exception as exc:  # rate limit, transient network, ...
                if attempt == args.max_retries - 1:
                    return f"{name}: {type(exc).__name__}: {exc}"
                # Back off hard on 429s; the host is rate limited without a token.
                time.sleep(min(120.0, 2**attempt + random.random() * 5))
        return None

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fetch, f) for f in pending]
        for fut in as_completed(futures):
            err = fut.result()
            if err:
                failed.append(err)

    n_json = sum(1 for _ in (dest / "data").rglob("*.json")) if (dest / "data").exists() else 0
    n_png = sum(1 for _ in (dest / "images").rglob("*.png")) if (dest / "images").exists() else 0
    print(f"[final] json={n_json:,} png={n_png:,} elapsed={(time.time()-start)/60:.1f} min", flush=True)

    if failed:
        print(f"[final] {len(failed)} files failed:", flush=True)
        for line in failed[:20]:
            print(f"  {line}", flush=True)
        return 1
    print("[final] STATUS: COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
