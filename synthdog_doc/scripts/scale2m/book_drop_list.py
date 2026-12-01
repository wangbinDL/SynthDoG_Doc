"""Book pages of garbled source documents (v2 step 2 -> drop list): for every wave root, the book pages' source library
row (page meta.stream.pack = plan unit pack_pid -> pack_idx = library _idx), joined with the per-document verdicts of
book_doc_verdicts.py. Garbled -> drop ('book_text_garbled'); minor -> flag ('book_text_minor').

  python3 book_drop_list.py --manifest <dataset>/manifest.json --verdicts <dir>/sol --out <dir>
      [--root-map w01=<root>,...]   (override wave roots, e.g. the v2 roots after re-rendering)
Writes <out>/book_drops.jsonl ({wave, name, lang, idx, reasons}), <out>/book_minor.jsonl and <out>/book_drop_stats.json
(per language: book pages, dropped, minor, kept; pages without a resolvable source).
"""
import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

J = Path("/mnt/wangbin02-jfs/processed/synthdog_doc")


def plan_index(wave):
    """(lang, pack_pid) -> library _idx of the wave's prose units."""
    idx = {}
    for x in open(J / "content_2m" / wave / "_plan.jsonl", encoding="utf-8"):
        c = json.loads(x)
        for u in c.get("units") or []:
            if u.get("pack_kind") == "prose":
                idx[(c["lang"], u.get("pack_pid"))] = u.get("pack_idx")
    return idx


def one_wave(args):
    wave, root, verdicts = args
    idx = plan_index(wave)
    drops, minor, st = [], [], defaultdict(Counter)
    for f in sorted(Path(root, "shards").glob("book__*.parquet")):
        for r in pq.read_table(str(f), columns=["name", "lang", "meta"]).to_pylist():
            lg = r["lang"]
            pack = (json.loads(r["meta"] or "{}").get("stream") or {}).get("pack")
            i = idx.get((lg, pack))
            st[lg]["pages"] += 1
            v = (verdicts.get(lg) or {}).get(i)
            if i is None or v is None:
                st[lg]["unresolved"] += 1
                continue
            if v == "garbled":
                st[lg]["dropped"] += 1
                drops.append({"wave": wave, "name": r["name"], "lang": lg, "idx": i, "reasons": ["book_text_garbled"]})
            elif v == "minor":
                st[lg]["minor"] += 1
                minor.append({"wave": wave, "name": r["name"], "lang": lg, "idx": i})
    return wave, drops, minor, {k: dict(v) for k, v in st.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--verdicts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--root-map", default="")
    a = ap.parse_args()
    man = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    roots = {w["wave"]: w["root"] for w in man["waves"]}
    roots.update(dict(x.split("=", 1) for x in a.root_map.split(",") if x))
    verdicts = {}
    for f in Path(a.verdicts).glob("*.jsonl"):
        d = {}
        for x in open(f, encoding="utf-8"):
            r = json.loads(x)
            if r.get("verdict") != "error" or r["idx"] not in d:
                d[r["idx"]] = r["verdict"]
        verdicts[f.stem] = d
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    drops, minor, stats = [], [], defaultdict(Counter)
    with ProcessPoolExecutor(16) as ex:
        for wave, d, m, st in ex.map(one_wave, [(w, r, verdicts) for w, r in roots.items()]):
            drops += d
            minor += m
            for lg, c in st.items():
                stats[lg].update(c)
            print(f"WAVE {wave} book pages {sum(c.get('pages', 0) for c in st.values())} dropped {len(d)} minor {len(m)} "
                  f"unresolved {sum(c.get('unresolved', 0) for c in st.values())}", flush=True)
    for lg, c in stats.items():
        c["kept"] = c["pages"] - c["dropped"]
    with open(out / "book_drops.jsonl", "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in drops)
    with open(out / "book_minor.jsonl", "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in minor)
    (out / "book_drop_stats.json").write_text(json.dumps({lg: dict(c) for lg, c in sorted(stats.items())}, indent=1),
                                              encoding="utf-8")
    for lg, c in sorted(stats.items()):
        print(f"LANG {lg:8s} book pages {c['pages']:6d} dropped {c['dropped']:6d} minor {c['minor']:5d} kept {c['kept']:6d} "
              f"unresolved {c['unresolved']}", flush=True)
    print(f"BOOK_DROP_LIST_DONE dropped {len(drops)} minor {len(minor)}", flush=True)


if __name__ == "__main__":
    main()
