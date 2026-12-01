"""Photo paths that do not exist, for SDD_MISSING_PATHS (imagepool.path_exists): every row of every photo-pool index
(<asset dir>/<kind>/index.jsonl of the given asset dirs) and every photo of every pack photo file
(content_2m/<wave>/<lang>/*_photos.jsonl), checked once with a thread pool instead of in every render process.
  python3 missing_paths.py --assets <dir>,<dir> --content <J>/content_2m --out <file>
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True)
    ap.add_argument("--content", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    paths = set()
    for d in a.assets.split(","):
        for idx in Path(d).glob("*/index.jsonl"):
            for line in open(idx, encoding="utf-8"):
                try:
                    paths.add(json.loads(line)["path"])
                except (ValueError, KeyError):
                    pass
    n_pool = len(paths)
    for f in Path(a.content).glob("*/*/*_photos.jsonl"):
        for line in open(f, encoding="utf-8"):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            for p in d.get("photos") or []:
                if p.get("path"):
                    paths.add(p["path"])
    print(f"paths: pool {n_pool}, all {len(paths)}", flush=True)
    paths = sorted(paths)
    with ThreadPoolExecutor(128) as ex:
        ok = list(ex.map(lambda p: Path(p).exists(), paths, chunksize=256))
    missing = [p for p, o in zip(paths, ok) if not o]
    tmp = Path(a.out + ".tmp")
    tmp.write_text("".join(p + "\n" for p in missing), encoding="utf-8")
    tmp.replace(a.out)
    print(f"MISSING_PATHS_DONE checked {len(paths)} missing {len(missing)} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
