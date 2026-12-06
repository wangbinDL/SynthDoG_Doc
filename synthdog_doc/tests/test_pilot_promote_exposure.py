"""Exercise promotion, backfill and failure isolation without cluster or portal access."""

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pilot_promote_exposure as feed  # noqa: E402


def put(path, value):
    raw = json.dumps(value).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def board(tmp_path):
    root = tmp_path / "pilot"
    root.mkdir()
    (tmp_path / "portal_src").mkdir()
    for name in ("portal_refresh.lock", "hourly_report.lock"):
        (root / name).touch()
    clock = dt.datetime.now(dt.timezone.utc)
    stamp = clock.isoformat()
    train = {
        "platform": {"phase": "Running"},
        "rjob": "training",
        "run_dir": "/runs/A",
        "training_steps": [3100, 20304],
    }
    (root / "train").mkdir()
    put(
        root / "train/platform.latest.json",
        {
            "returncode": 0,
            "epoch": clock.timestamp(),
            "job": {
                "metadata": {"name": "training", "uid": "uid"},
                "status": {"phase": "Running"},
            },
        },
    )
    put(
        root / "pilot_watch.latest.json",
        {"observed_at": stamp, "tasks": {"train_arm_a_retry6": train}},
    )
    registered = prev = None
    checkpoints = []
    for step in (1000, 2000, 3000):
        folder = root / f"a16_prefix{step}_language_20261204_v1"
        folder.mkdir()
        ckpt = f"/assets/A/v0/checkpoint-{step}"
        url = f"/reports/{step}.json"
        inp = dict(
            checkpoint=ckpt,
            checkpoint_root="/assets/A",
            output=url,
            training_uid="uid",
            training_rjob="training",
            step=step,
            world=16,
        )
        result = dict(
            status="actual_training_prefix_by_language_verified",
            at=stamp,
            checkpoint=ckpt,
            step=step,
            world=16,
            per_rank=step * 16,
            trace_rows=step * 256,
            all_supervised_tokens=step * 500,
            training_uid="uid",
            script_sha256="one",
            helper_sha256="two",
            rank_order_matches_16_replays=True,
            previous_16_prefix_digests_match=True,
            synthetic=dict(
                planned_unique=204276,
                consumed_unique=step,
                occurrences=step + 1,
                supervised_tokens=step * 2,
            ),
        )
        if prev:
            pred, ir, rr, pp = prev
            inp.update(
                previous_proof=str(pred / "verified_host_readback.json"),
                previous_proof_sha256=pp,
                previous_inputs=str(pred / "inputs.json"),
                previous_inputs_sha256=ir,
                previous_sha256=rr,
                previous_step=step - 1000,
            )
            result.update(previous_step=step - 1000, prior_result_sha256=rr)
            put(
                folder / "request.json",
                dict(
                    job="training",
                    uid="uid",
                    previous_step=step - 1000,
                    step=step,
                    previous_dir=pred.name,
                    previous_sha=rr,
                    files={"audit.py": "one", "audit_prefix.py": "two"},
                ),
            )
        ir = put(folder / "inputs.json", inp)
        rr = put(folder / "result.json", {**result, "inputs_sha256": ir})
        ident = dict(
            name=f"worker-{step}",
            uid=f"cpu-{step}",
            replica_uid=f"rep-{step}",
            node="writer",
        )
        put(folder / "identity.json", ident)
        pp = put(
            folder / "verified_host_readback.json",
            dict(
                status=f"verified_logged_training_inputs_at_{step}_only",
                sha256=rr,
                bytes=(folder / "result.json").stat().st_size,
                training_uid="uid",
                phase="Succeeded",
                client_exit=0,
                business_exit=0,
                writer_node="writer",
                reader_node="reader",
                report_jfs=url,
                synthetic=result["synthetic"],
                trace_rows=result["trace_rows"],
                all_supervised_tokens=result["all_supervised_tokens"],
                at=stamp,
                cpu_job=ident["name"],
                uid=ident["uid"],
                writer_replica_uid=ident["replica_uid"],
                reader_job_uid="uid",
                replicas={"succeeded": 1},
                languages=20,
                cells=180,
            ),
        )
        for name in ("client", "business", "coordinator"):
            (folder / (name + ".exit")).write_text("0\n")
        if registered is None:
            registered = dict(
                directory=folder.name,
                training_directory="train",
                run_dir="/runs/A",
                verification_sha256=pp,
            )
        checkpoints.append(folder)
        prev = folder, ir, rr, pp
    e = feed.verified_page_exposure(root, registered, train, stamp)
    meta = tmp_path / "portal_src/pilot_qwen35.json"
    put(
        meta,
        dict(
            note="before; " + feed.note(e) + "; after",
            synthetic_page_audit=registered,
            baselines={"score": 0},
            runs=[{"score": None}],
        ),
    )
    return root, meta, checkpoints


def test_update_after_two_audited_saves_and_repeat(board):
    root, meta, (_, mid, last) = board
    preview = feed.promote(root, last.name, False)
    assert (
        preview["change_needed"]
        and not preview["applied"]
        and "第 1,000 步" in feed.read(meta)["note"]
    )
    done = feed.promote(root, last.name, True)
    v = feed.read(meta)
    assert done["applied"] and done["measurement"]["unique"] == 3000
    assert (
        v["synthetic_page_audit"]["directory"] == last.name
        and "第 3,000 步" in v["note"]
    )
    assert v["baselines"] == {"score": 0} and v["runs"] == [{"score": None}]
    raw = meta.read_bytes()
    assert not feed.promote(root, last.name, True)["applied"]
    with pytest.raises(ValueError, match="older"):
        feed.promote(root, mid.name, True)
    assert meta.read_bytes() == raw


@pytest.mark.parametrize(
    "fault",
    ["unfinished", "foreign_worker", "bad_parent", "future_proof", "changed_count"],
)
def test_partial_or_misbound_read_does_not_advance_either_renderer(board, fault):
    root, meta, (_, mid, last) = board
    raw = meta.read_bytes()
    if fault == "unfinished":
        (mid / "coordinator.exit").write_text("1")
    elif fault == "foreign_worker":
        put(
            last / "identity.json",
            {**feed.read(last / "identity.json"), "uid": "other"},
        )
    elif fault == "bad_parent":
        put(
            last / "request.json",
            {**feed.read(last / "request.json"), "previous_sha": "bad"},
        )
    elif fault == "future_proof":
        p = last / "verified_host_readback.json"
        put(
            p,
            {
                **feed.read(p),
                "at": (
                    dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=1)
                ).isoformat(),
            },
        )
    else:
        p = last / "result.json"
        v = feed.read(p)
        v["synthetic"]["occurrences"] += 1
        put(p, v)
    with pytest.raises(ValueError):
        feed.promote(root, last.name, True)
    assert meta.read_bytes() == raw
