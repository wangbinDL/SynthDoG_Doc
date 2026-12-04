"""Publish an independently verified A input count for the existing benchmark and hourly renderer."""

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path

from pilot_hourly_report import aware_time, latest_attempt, verified_page_exposure


class NotYetObserved(ValueError):
    """The live training snapshot has not caught up with the CPU reader."""


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def directory(root, name):
    need(
        isinstance(name, str)
        and re.fullmatch(r"a16_prefix[0-9]+_language_[0-9]{8}_v[0-9]+", name),
        "unexpected input-count directory",
    )
    folder = root / name
    need(
        folder.resolve() == folder and folder.is_dir(),
        "missing or redirected input-count directory",
    )
    return folder


def note(e):
    return (
        f"A 组截至第 {e['step']:,} 步，已见 {e['unique']:,} / {e['planned']:,} 张不同合成页"
        f"（{e['unique'] / e['planned']:.2%}）。同期 {e['rows']:,} 次实际读取中，合成整页占 "
        f"{e['visits']:,} 次（{e['visits'] / e['rows']:.2%}），贡献 {e['tokens'] / e['total_tokens']:.2%} "
        "的监督输出 token。覆盖 20 种语言或书写体系、9 类文档；数量已核对到该保存步，模型成绩另计。"
    )


def extend(root, folder, pin, before, train, observed):
    """Accept only a successful reader whose frozen inputs name the exact preceding measurement."""
    request = read(folder / "request.json")
    inputs_raw = (folder / "inputs.json").read_bytes()
    result_raw = (folder / "result.json").read_bytes()
    inputs, result = json.loads(inputs_raw), json.loads(result_raw)
    ident = read(folder / "identity.json")
    proof_raw = (folder / "verified_host_readback.json").read_bytes()
    proof = json.loads(proof_raw)
    prev = directory(root, pin["directory"])
    anchor_raw = (prev / "result.json").read_bytes()
    anchor = json.loads(anchor_raw)
    step = request["step"]
    need(
        digest(anchor_raw) == before["result_sha256"]
        and digest(result_raw) == proof["sha256"]
        and digest(inputs_raw) == result["inputs_sha256"]
        and len(result_raw) == proof["bytes"]
        and inputs["previous_proof"] == str(prev / "verified_host_readback.json")
        and inputs["previous_inputs"] == str(prev / "inputs.json")
        and inputs["previous_inputs_sha256"] == anchor["inputs_sha256"]
        and inputs["previous_proof_sha256"] == pin["verification_sha256"]
        and request["previous_dir"] == prev.name
        and request["previous_sha"]
        == inputs["previous_sha256"]
        == result["prior_result_sha256"]
        == before["result_sha256"]
        and inputs["previous_step"]
        == request["previous_step"]
        == result["previous_step"]
        == before["step"]
        < step
        and folder.name.split("_")[1] == f"prefix{step}"
        and result["script_sha256"]
        == anchor["script_sha256"]
        == request["files"]["audit.py"]
        and result["helper_sha256"]
        == anchor["helper_sha256"]
        == request["files"]["audit_prefix.py"],
        "input count is not a continuation of the published audit",
    )
    need(
        all(
            (folder / (k + ".exit")).read_text().strip() == "0"
            for k in ("client", "business", "coordinator")
        )
        and proof["cpu_job"] == ident["name"]
        and proof["uid"] == ident["uid"]
        and proof["writer_replica_uid"] == ident["replica_uid"]
        and proof["writer_node"] == ident["node"]
        and proof["replicas"].get("succeeded") == 1
        and not any(
            proof["replicas"].get(k)
            for k in (
                "active",
                "failed",
                "running",
                "starting",
                "pending",
                "stopped",
                "terminating",
                "unknown",
            )
        )
        and proof["reader_job_uid"]
        == proof["training_uid"]
        == result["training_uid"]
        == request["uid"]
        == before["training_uid"]
        and request["job"] == train["rjob"]
        and result["step"] == step
        and result["rank_order_matches_16_replays"] is True
        and result["previous_16_prefix_digests_match"] is True
        and (proof["languages"], proof["cells"]) == (20, 180),
        "missing successful CPU readback for this training",
    )
    if aware_time(proof["at"]) > aware_time(observed):
        raise NotYetObserved("awaiting a training snapshot dated after the readback")
    new_pin = {
        **pin,
        "directory": folder.name,
        "verification_sha256": digest(proof_raw),
    }
    after = verified_page_exposure(root, new_pin, train, observed)
    need(
        after
        and after["step"] == step
        and before["planned"] == after["planned"]
        and 0
        <= after["unique"] - before["unique"]
        <= after["visits"] - before["visits"]
        <= after["rows"] - before["rows"]
        and 0
        <= after["tokens"] - before["tokens"]
        <= after["total_tokens"] - before["total_tokens"],
        "live identity, page count or token count disagrees",
    )
    return new_pin, after


def select(root, pilot, target, snapshot, now):
    pin = pilot["synthetic_page_audit"]
    need(
        not pilot.get("synthetic_page_trace"),
        "a separately published live measurement needs reconciliation",
    )
    train = latest_attempt(snapshot["tasks"], "train_arm_a")
    need(
        train.get("client_exit") is None
        and (train.get("platform") or {}).get("phase") == "Running",
        "intermediate page counts require a running training attempt",
    )
    observed = snapshot["observed_at"]
    if not -60 <= (now - aware_time(observed)).total_seconds() <= 300:
        raise NotYetObserved("training observation is stale")
    base = verified_page_exposure(root, pin, train, observed)
    if base is None:
        raise NotYetObserved(
            "published count does not bind to the current training observation"
        )
    folder = directory(root, target)
    chain = []
    while folder.name != pin["directory"]:
        need(folder not in chain and len(chain) < 8, "cannot reach the published count")
        need(
            int(folder.name.split("_")[1][6:]) > base["step"],
            "refusing an older or unrelated count",
        )
        chain.append(folder)
        req = read(folder / "request.json")
        need(req["step"] > base["step"], "refusing an older or unrelated count")
        folder = directory(root, req["previous_dir"])
    count = base
    for child in reversed(chain):
        pin, count = extend(root, child, pin, count, train, observed)
    old_text = note(base)
    need(
        pilot["note"].count(old_text) == 1,
        "the page no longer has the registered predecessor text",
    )
    return {
        **pilot,
        "synthetic_page_audit": pin,
        "note": pilot["note"].replace(old_text, note(count)),
    }, count


def promote(root, target, apply):
    """Both renderers read the same input. Keep score metadata intact under their existing locks."""
    root = root.resolve()
    path = root.parent / "portal_src" / "pilot_qwen35.json"
    with (
        (root / "portal_refresh.lock").open("r") as portal,
        (root / "hourly_report.lock").open("r") as hourly,
    ):
        for handle in (portal, hourly):
            fcntl.flock(handle, fcntl.LOCK_EX)
        raw = path.read_bytes()
        pilot = json.loads(raw)
        updated, count = select(
            root,
            pilot,
            target,
            read(root / "pilot_watch.latest.json"),
            dt.datetime.now(dt.timezone.utc),
        )
        changed = updated != pilot
        if apply and changed:
            tmp = None
            try:
                with tempfile.NamedTemporaryFile(
                    dir=path.parent, delete=False
                ) as stream:
                    tmp = stream.name
                    os.fchmod(stream.fileno(), path.stat().st_mode & 0o777)
                    stream.write(
                        json.dumps(updated, ensure_ascii=False, indent=2).encode()
                    )
                    stream.flush()
                    os.fsync(stream.fileno())
                need(
                    path.read_bytes() == raw, "portal input changed during registration"
                )
                os.replace(tmp, path)
            finally:
                if tmp:
                    Path(tmp).unlink(missing_ok=True)
    return dict(
        applied=bool(apply and changed),
        change_needed=changed,
        measurement=count,
        verification_sha256=updated["synthetic_page_audit"]["verification_sha256"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--folder", required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument(
        "--wait-seconds", type=int, choices=range(0, 301), default=0, metavar="0..300"
    )
    args = parser.parse_args()
    until = time.monotonic() + args.wait_seconds
    while True:
        try:
            print(
                json.dumps(
                    promote(args.root, args.folder, args.apply), ensure_ascii=False
                )
            )
            break
        except NotYetObserved:
            if time.monotonic() >= until:
                raise
            time.sleep(min(10, max(0, until - time.monotonic())))
