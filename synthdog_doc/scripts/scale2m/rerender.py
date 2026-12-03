"""Re-render the 2M run's chunks affected by the engine fixes (v2 step 4) and assemble complete v2 wave roots.

Affected chunks (by plan tag <type>__<lang>__cNN):
  every chunk of the 8 hyphenating languages (en es fr pt id ru de it: line ground truth merged at broken words), and
  ppt (text annotated but not visible), exam (wrapped running header over the first question), paper_single
  (manuscript running header) chunks of every language.
  select   : <J>/scale2m_v2/<W>/_plan_rerender.jsonl = the affected chunks of each wave's content_2m/<W>/_plan.jsonl
             (same seeds and units: wave_rerender.sh renders them into <J>/scale2m_v2/_render/<W>)
  assemble : <J>/scale2m_v2/<W>/shards/<tag>.parquet = the re-rendered shard (moved from _render) for affected tags,
             a symlink to the v1 shard otherwise; v1 _gen_log_* linked, the new logs moved in as _gen_log_fixv2_*
             (verify_noreuse lets a _fix log override the first pass); refuses a wave whose re-render is incomplete
  status   : affected chunks / rendered shards per wave
  python3 rerender.py select|assemble|status --manifest <v1 manifest.json> [--waves a07,...] [--only tag,tag]
"""
import argparse
import json
import os
import shutil
from pathlib import Path

J = Path("/mnt/wangbin02-jfs/processed/synthdog_doc")
V2 = Path(os.environ.get("V2ROOT") or J / "scale2m_v2")   # V2ROOT: a canary root
HYPH = {"en", "es", "fr", "pt", "id", "ru", "de", "it"}
TYPES = {"ppt", "exam", "paper_single"}


def affected(tag):
    t, lg = tag.split("__")[:2]
    return lg in HYPH or t in TYPES


def waves_of(a):
    man = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    roots = {w["wave"]: Path(w["root"]) for w in man["waves"]}
    if a.waves:
        roots = {w: roots[w] for w in a.waves.split(",")}
    return roots


def select(a):
    only = {x for x in a.only.split(",") if x}
    tot = pages = 0
    for w, root in waves_of(a).items():
        plan = [json.loads(x) for x in open(J / "content_2m" / w / "_plan.jsonl", encoding="utf-8") if x.strip()]
        sel = [c for c in plan if (c["tag"] in only if only else affected(c["tag"]))]
        (V2 / w).mkdir(parents=True, exist_ok=True)
        tmp = V2 / w / "_plan_rerender.jsonl.tmp"
        tmp.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in sel), encoding="utf-8")
        tmp.replace(V2 / w / "_plan_rerender.jsonl")
        tot += len(sel)
        pages += sum(c.get("pages", 0) for c in sel)
        print(f"SELECT {w} chunks {len(sel)} / {len(plan)} planned pages {sum(c.get('pages', 0) for c in sel)}", flush=True)
    print(f"SELECT_DONE chunks {tot} planned pages {pages}", flush=True)


def assemble(a):
    bad = 0
    for w, root in waves_of(a).items():
        sel = [json.loads(x)["tag"] for x in open(V2 / w / "_plan_rerender.jsonl", encoding="utf-8") if x.strip()]
        rdir = V2 / "_render" / w
        new = {p.stem: p for p in (rdir / "shards").glob("*.parquet")} if (rdir / "shards").exists() else {}
        # an affected chunk must be re-rendered if v1 has a shard for it (w02's 4 exam chunks were empty in v1 already)
        missing = [t for t in sel if t not in new and not (V2 / w / "shards" / f"{t}.parquet").is_file()
                   and (root / "shards" / f"{t}.parquet").exists()]
        if missing:
            print(f"ASSEMBLE {w} REFUSED: {len(missing)} affected shards not rendered, e.g. {missing[:3]}", flush=True)
            bad += 1
            continue
        out = V2 / w / "shards"
        out.mkdir(parents=True, exist_ok=True)
        n_new = n_link = 0
        for f in sorted((root / "shards").glob("*.parquet")):
            dst = out / f.name
            if f.stem in sel:
                if f.stem in new:
                    shutil.move(str(new[f.stem]), str(dst))
                n_new += 1
            elif not dst.exists():
                os.symlink(f, dst)
                n_link += 1
            else:
                n_link += 1
        for t in sel:                       # an affected chunk the v1 wave had no shard for (empty in v1)
            if t in new and not (out / f"{t}.parquet").exists():
                shutil.move(str(new[t]), str(out / f"{t}.parquet"))
                n_new += 1
        for g in sorted(root.glob("_gen_log_*.jsonl")):
            if not (V2 / w / g.name).exists():
                os.symlink(g, V2 / w / g.name)
        for g in sorted(rdir.glob("_gen_log_*.jsonl")):
            shutil.move(str(g), str(V2 / w / g.name.replace("_gen_log_", "_gen_log_fixv2_")))
        print(f"ASSEMBLE {w} re-rendered {n_new} linked {n_link}", flush=True)
    print("ASSEMBLE_DONE" if not bad else f"ASSEMBLE_INCOMPLETE {bad}", flush=True)


def status(a):
    for w in waves_of(a):
        p = V2 / w / "_plan_rerender.jsonl"
        n = sum(1 for _ in open(p)) if p.exists() else 0
        r = len(list((V2 / "_render" / w / "shards").glob("*.parquet"))) if (V2 / "_render" / w / "shards").exists() else 0
        s = len(list((V2 / w / "shards").glob("*.parquet"))) if (V2 / w / "shards").exists() else 0
        print(f"STATUS {w} affected {n} rendered {r} assembled {s}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("select", "assemble", "status"))
    ap.add_argument("--manifest", default="/data/synthdog-doc/scale-2m/dataset/manifest.json")
    ap.add_argument("--waves", default="")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    {"select": select, "assemble": assemble, "status": status}[a.cmd](a)


if __name__ == "__main__":
    main()
