#!/usr/bin/env python
"""Verify all arXiv / DOI / HTTP references in the paper markdown are reachable."""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import requests


URL_RE = re.compile(r"https?://[^\s\)\]\>]+", re.IGNORECASE)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paper", required=True)
    parser.add_argument("--output", default="logs/reference_verification.log")
    parser.add_argument("--timeout", type=int, default=15)
    args = parser.parse_args()

    text = Path(args.paper).read_text(encoding="utf-8", errors="ignore")
    urls = sorted(set(URL_RE.findall(text)))
    print(f"Found {len(urls)} URLs in {args.paper}")

    log_lines = []
    n_ok = 0
    n_fail = 0
    for u in urls:
        try:
            r = requests.head(u, allow_redirects=True, timeout=args.timeout,
                              headers={"User-Agent": "Mozilla/5.0 ReferenceVerifier"})
            if r.status_code >= 400:
                # try GET as some servers reject HEAD
                r = requests.get(u, allow_redirects=True, timeout=args.timeout,
                                 headers={"User-Agent": "Mozilla/5.0 ReferenceVerifier"})
            status = r.status_code
            ok = status < 400
            line = f"{'OK ' if ok else 'BAD'} {status} {u}"
        except Exception as e:
            line = f"BAD ERR {u} :: {type(e).__name__}: {e}"
            ok = False
        log_lines.append(line)
        print(line)
        if ok:
            n_ok += 1
        else:
            n_fail += 1
        time.sleep(0.1)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.output).open("w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")
        f.write(f"\nSUMMARY: ok={n_ok} fail={n_fail} total={len(urls)}\n")
    print(f"\nSUMMARY: ok={n_ok} fail={n_fail} total={len(urls)}")
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
