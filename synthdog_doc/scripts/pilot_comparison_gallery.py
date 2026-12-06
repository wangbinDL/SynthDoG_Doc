"""Export nine scored pages for the model comparison portal. No inference is run."""

import argparse
import hashlib
import importlib
import io
import json
import re
import sys
from pathlib import Path

from PIL import Image

SETS = ("official", "synthetic", "real")
ARMS = ("original-v2", "arm-a-v2", "arm-b-v2", "arm-c-v2")
METHODS = ("one_stage", "two_stage")
REF = {
    "MinerU2.5-Pro": "MinerU2.5-Pro",
    "PaddleOCR-VL-1.6": "PaddleOCR-VL-1.6",
    "Qwen3.5-4B": "Qwen3.5-4B · 参考 8K",
    "Qwen3.8-27B": "Qwen3.8-27B",
    "gpt-6.1-sol": "GPT-6.1-Sol",
    "gpt-6-astra": "GPT-6-Astra",
    "claude-opus-5-5-pretrain": "Claude Opus 5.5",
    "Step-5-preview-pretrain": "Step-5 Preview",
}
# Chosen before reading any prediction: each panel gets one table, formula, and text page.
LANG = {
    "official": (
        {"simplified_chinese", "traditional_chinese"},
        {"english"},
        {"simplified_chinese", "traditional_chinese", "english"},
    ),
    "synthetic": ({"ar"}, {"ja", "zh-Hans"}, {"nl", "pl"}),
    "real": ({"nl", "pl"}, {"en", "de", "ru"}, {"ar", "ja", "zh-Hans"}),
}
KINDS = ("table", "equation_isolated", "text_block")
CODES = {"table": "table", "equation_isolated": "formula", "text_block": "text"}
RX = {
    "table": re.compile(
        r"<table\b|\\begin\{(?:longtable|tabular\*?)\}|^\s*\|[^|\n]+\|", re.I | re.M
    ),
    "formula": re.compile(
        r"\$\$|\\\[|\\begin\{(?:align\*?|equation\*?|gather\*?|matrix)\}|(?<!\\)\$[^$\n]{1,150}\$"
    ),
    "text": None,
}
RUN_DIR = {"real": "real1591", "synthetic": "bench1980"}
PIN = "6685af692b116d151fc7be3796d6949693ea3a74cd21c12d4f59e0743d2001c7"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def need(ok, text):
    if not ok:
        raise ValueError(text)


def verified(p, pin):
    blob = p.read_bytes()
    need(digest(blob) == pin, "changed input " + str(p))
    return json.loads(blob)


def save(path, raw):
    if path.exists():
        need(path.read_bytes() == raw, "refusing to replace changed " + path.name)
    else:
        with path.open("xb") as f:
            f.write(raw)


def block_text(b):
    return str(b.get("html") or b.get("latex") or b.get("text") or "").strip()


def ground(page, kind):
    info = page["page_info"]
    candidates = []
    for item in page["layout_dets"]:
        if (
            item["category_type"] != kind
            or item.get("ignore")
            or len(block_text(item)) < 12
        ):
            continue
        poly = item.get("poly") or []
        if len(poly) != 8:
            continue
        w, h = info["width"], info["height"]
        coords = [
            max(0, min(poly[::2]) / w),
            max(0, min(poly[1::2]) / h),
            min(1, max(poly[::2]) / w),
            min(1, max(poly[1::2]) / h),
        ]
        if coords[0] >= coords[2] or coords[1] >= coords[3]:
            continue
        candidates.append((item, coords))
    if not candidates:
        return None
    return max(candidates, key=lambda x: (x[1][2] - x[1][0]) * (x[1][3] - x[1][1]))


def choose(ds, gt):
    selected = []
    for j, kind in enumerate(KINDS):
        options = []
        for row in gt:
            info = row["page_info"]
            name = Path(info["image_path"]).name
            attrs = info["page_attribute"]
            lang = attrs.get("sdd_lang") or attrs["language"]
            if lang not in LANG[ds][j] or name in [p[1] for p in selected]:
                continue
            target = ground(row, kind)
            if not target:
                continue
            token = (
                "sdd-comparison-visual-v1|" + ds + "|" + kind + "|" + name
            ).encode()
            options.append((digest(token), name, row, target))
        need(bool(options), f"no examples: {ds}/{kind}")
        selected.append(min(options, key=lambda x: x[0]))
    return selected


def snippet(markdown, kind, status):
    txt = markdown.strip()
    pattern = RX[kind]
    match = pattern.search(txt) if pattern else None
    return {
        "status": status,
        "length": len(txt),
        "prefix": txt[:700],
        "near": txt[match.start() : match.start() + 650] if match else None,
    }


def ref_dir(assets, refs, ds, model):
    if ds != "official":
        return (
            (refs / "step5_preview" if model == "Step-5-preview-pretrain" else refs)
            / RUN_DIR[ds]
            / "md"
            / model
        )
    base = assets / "official1651"
    if model == "Step-5-preview-pretrain":
        return base / "step5-preview-20261203-v1/score-inputs/md" / model
    group = (
        "local"
        if model in ("Qwen3.5-4B", "MinerU2.5-Pro", "PaddleOCR-VL-1.6")
        else "more0"
        if model in ("Qwen3.8-27B", "claude-opus-5-5-pretrain")
        else "more1"
    )
    return base / ("score_inputs_" + group) / "md" / model


def build(root, assets, refs, out, receipt):
    from pilot_crop_localization import replay

    co = verified(root / "eval_contract_v2_frozen.json", PIN)
    runtime = root / "runtime_eval_v2"
    for f in (
        "pilot_twostage.py",
        "ts_build.py",
        "docparse/evaluate/twostage_build.py",
    ):
        need(
            digest((runtime / f).read_bytes()) == co["runtime"]["files"][f],
            "wrong cropping rules",
        )
    sys.path.insert(0, str(runtime))
    parser = importlib.import_module("pilot_twostage")
    cutter = importlib.import_module("ts_build")
    need(cutter.TS_RECORD_KEY == "index", "wrong crop ID protocol")
    pop = (assets / "eval_contract_v2/pages.jsonl").read_bytes()
    need(digest(pop) == co["population_sha256"], "wrong evaluation pages")
    all_pages = [json.loads(line) for line in pop.splitlines()]
    by_name = {(p["dataset"], p["name"]): p for p in all_pages}
    need(len(by_name) == len(all_pages) == 5514, "invalid page manifest")
    out.mkdir(parents=True, exist_ok=True)
    models = {**REF}
    for lab, arm in zip(("未微调", "A", "B", "C"), ARMS, strict=True):
        for st, how in zip(METHODS, ("整页直出", "两阶段"), strict=True):
            models[arm + "/" + st] = lab + " · " + how + "（试点 16K）"
    examples = {}
    marks = {}
    proofs = {}
    for ds in SETS:
        gt = verified(Path(co["datasets"][ds]["gt"]), co["datasets"][ds]["gt_sha256"])
        for kind, (_, name, row, (block, coords)) in zip(
            KINDS, choose(ds, gt), strict=True
        ):
            k = CODES[kind]
            tag = ds + "-" + k
            pg = by_name[ds, name]
            blob = Path(pg["image"]).read_bytes()
            need(
                len(blob) == pg["image_bytes"] and digest(blob) == pg["image_sha256"],
                "different source image",
            )
            info = row["page_info"]
            attrs = info["page_attribute"]
            with Image.open(io.BytesIO(blob)) as im:
                need(
                    im.size == (info["width"], info["height"]),
                    "wrong GT coordinate frame",
                )
                im = im.convert("RGB")
                im.thumbnail((1150, 1450), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, format="WEBP", quality=80, method=4)
            save(out / (tag + ".webp"), buf.getvalue())
            e = {
                "id": tag,
                "set": ds,
                "kind": k,
                "page": name,
                "image": tag + ".webp",
                "preview_sha256": digest(buf.getvalue()),
                "width": info["width"],
                "height": info["height"],
                "language": attrs.get("sdd_lang") or attrs["language"],
                "doc": attrs.get("sdd_doc_type") or attrs.get("data_source"),
                "gt_box": [round(c, 6) for c in coords],
                "gt_snippet": block_text(block)[:450],
                "outputs": {},
                "crops": {},
            }
            examples[tag] = e
            marks[pg["record_id"]] = e
            proof = proofs[tag] = {
                "source_image_sha256": pg["image_sha256"],
                "pred_sha256": {},
            }
            for model in REF:
                path = ref_dir(assets, refs, ds, model) / (Path(name).stem + ".md")
                data = path.read_bytes()
                txt = data.decode()
                e["outputs"][model] = snippet(
                    txt, k, "saved" if txt.strip() else "empty"
                )
                proof["pred_sha256"][model] = digest(data)
    for arm in ARMS:
        local = (root / "eval" / arm / "DONE.json").read_bytes()
        folder = assets / "eval_inference" / arm
        need((folder / "DONE.json").read_bytes() == local, "inference summary differs")
        done = json.loads(local)
        need(
            done["label"] == arm
            and done["contract_sha256"] == PIN
            and done["status"] == "inference_complete",
            "wrong inference",
        )
        for ds in SETS:
            for st in METHODS:
                s = done["results"][st][ds]
                p = Path(s["raw"])
                need(
                    p.parent == folder / ds
                    and s["pages"] == co["datasets"][ds]["pages"],
                    "wrong output file",
                )
                want = {v["page"]: v for v in examples.values() if v["set"] == ds}
                check = hashlib.sha256()
                found = set()
                with p.open("rb") as fp:
                    for line in fp:
                        check.update(line)
                        row = json.loads(line)
                        if row["record_id"] not in want:
                            continue
                        e = want[row["record_id"]]
                        key = arm + "/" + st
                        need(
                            row["record_id"] not in found
                            and row["source_record_id"] in marks
                            and marks[row["source_record_id"]] is e,
                            "wrong page",
                        )
                        found.add(row["record_id"])
                        txt = row["pred_markdown"]
                        e["outputs"][key] = snippet(txt, e["kind"], row["status"])
                        proofs[e["id"]]["pred_sha256"][key] = digest(txt.encode())
                need(
                    found == want.keys() and check.hexdigest() == s["sha256"],
                    "unverified predictions",
                )
        for slot in range(8):
            sub = {
                p["record_id"]: marks[p["record_id"]]
                for p in all_pages[slot::8]
                if p["record_id"] in marks
            }
            if not sub:
                continue
            layouts = {}
            recorded = {rid: {} for rid in sub}
            for file in ("layout", "crops.input"):
                with (folder / f"shard{slot}" / (file + ".jsonl")).open() as inp:
                    for line in inp:
                        row = json.loads(line)
                        rid = row["record_id"].split("#", 1)[0]
                        if rid not in sub:
                            continue
                        if file == "layout":
                            need(rid not in layouts, "duplicate saved layout")
                            layouts[rid] = row["response"]
                        else:
                            need(
                                row["record_id"] not in recorded[rid],
                                "duplicate crop request",
                            )
                            recorded[rid][row["record_id"]] = row["order"]
            need(layouts.keys() == sub.keys(), "missing layout row")
            for rid, e in sub.items():
                w, h = e["width"], e["height"]
                boxes = replay(
                    rid, layouts[rid], (w, h), recorded[rid], parser, cutter, 4
                )
                e["crops"][arm] = {
                    t: [
                        [
                            round(x / (w if i % 2 == 0 else h), 6)
                            for i, x in enumerate(box)
                        ]
                        for box in li
                    ]
                    for t, li in boxes.items()
                }
    for e in examples.values():
        need(
            e["outputs"].keys() == models.keys() and e["crops"].keys() == set(ARMS),
            "example display incomplete",
        )
    public = (
        json.dumps(
            {"version": 1, "models": models, "examples": list(examples.values())},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        + "\n"
    ).encode()
    save(out / "examples.json", public)
    private = {
        "contract_sha256": PIN,
        "public_sha256": digest(public),
        "examples": proofs,
    }
    save(receipt, (json.dumps(private, indent=2, sort_keys=True) + "\n").encode())
    print(
        f"{len(examples)} pages, {sum(len(e['outputs']) for e in examples.values())} excerpts, {len(public)} bytes",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "assets", "refs", "out", "receipt"):
        ap.add_argument("--" + k, required=True, type=Path)
    a = ap.parse_args()
    build(a.root, a.assets, a.refs, a.out, a.receipt)
