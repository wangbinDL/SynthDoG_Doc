"""Reject plausible but incomplete training completion and readiness evidence."""
import copy
import json
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from accept_pilot_training import check_terminal, inspect_checkpoint  # noqa: E402
from prepare_pilot_training_ready import (  # noqa: E402
    check_acceptances, check_long_fixture, check_training_settings,
)


def test_platform_success_does_not_override_client_or_replica_failure(tmp_path):
    record = {"client_exit": 0, "run_dir": str(tmp_path), "command": f"bash {tmp_path}/run.sh",
              "status": {"phase": "Succeeded", "taskStatuses": {"worker": {"succeeded": 1}}}}
    check_terminal(record, tmp_path, 8)
    wrong_client = copy.deepcopy(record)
    wrong_client["client_exit"] = 1
    with pytest.raises(ValueError, match="client completion"):
        check_terminal(wrong_client, tmp_path, 8)
    wrong_task = copy.deepcopy(record)
    wrong_task["status"]["taskStatuses"]["worker"]["active"] = 1
    with pytest.raises(ValueError, match="replicas"):
        check_terminal(wrong_task, tmp_path, 8)
    wrong_entry = copy.deepcopy(record)
    wrong_entry["command"] = f"bash {tmp_path}/another-run.sh"
    with pytest.raises(ValueError, match="different worker entry"):
        check_terminal(wrong_entry, tmp_path, 8)


def checkpoint_fixture(tmp_path):
    checkpoint = tmp_path / "v0" / "checkpoint-4"
    checkpoint.mkdir(parents=True)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json"):
        (checkpoint / name).write_text("{}")
    (checkpoint / "args.json").write_text(json.dumps({"max_steps": 4, "output_dir": str(checkpoint.parent)}))
    (checkpoint / "trainer_state.json").write_text(json.dumps({
        "global_step": 4, "max_steps": 4, "log_history": [{"loss": 1.0, "grad_norm": 0.25}]}))
    name = "model-00001-of-00001.safetensors"
    (checkpoint / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": name}}))
    header = json.dumps({"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
    (checkpoint / name).write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 8)
    return checkpoint, name


def test_final_step_is_insufficient_when_checkpoint_payload_is_truncated(tmp_path):
    checkpoint, name = checkpoint_fixture(tmp_path)
    verified, _ = inspect_checkpoint(checkpoint, 4)
    assert verified["global_step"] == 4
    payload = checkpoint / name
    payload.write_bytes(payload.read_bytes()[:-1])
    with pytest.raises(ValueError, match="payload length"):
        inspect_checkpoint(checkpoint, 4)


def test_checkpoint_from_another_step_is_not_final(tmp_path):
    checkpoint, _ = checkpoint_fixture(tmp_path)
    with pytest.raises(ValueError, match="final optimizer step"):
        inspect_checkpoint(checkpoint, 5)


def acceptances_fixture():
    contract = {"world_size": 8, "gpu_name": "NVIDIA H800", "image": "image@sha256:pinned",
                "model": "/models/original", "training_flags": {"--max_length": "16384", "--packing": "false"},
                "long_canary": {"recipe_manifest": "/fixtures/long/MANIFEST.json",
                                "recipe_manifest_sha256": "long-fixture", "training_rows": 1024,
                                "optimizer_steps": 4, "source_plan_sha256": "plan",
                                "original_examples": 2, "max_actual_length": 12145,
                                "task_families": [["elements", "table"], ["synthetic", "markdown"]]}}
    plans, results = {}, {}
    for name in ("A_real_synth", "B_synth", "C_synth_elements"):
        plans[name] = {"training_rows": 512, "unique_rows": 511, "tail_repeats": 1,
                       "optimizer_steps": 2, "task_counts": {"markdown": 511}}
        results[name] = {"rows": 512, "unique_rows": 511, "tail_repeats": 1,
                         "optimizer_steps": 2, "unique_task_counts": {"markdown": 511}}
    manifest = {"status": "frozen", "arms": plans, "database_sha256": "plan"}
    verified = {"status": "recipe_files_verified", "recipe_manifest_sha256": "manifest", "plan_sha256": "plan",
                "arms": results, "all_occurrence_keys_and_labels_verified": True,
                "all_frozen_file_hashes_verified": True, "image_samples_per_shard": 8}
    canary = {"status": "long_canary_accepted", "world_size": 8, "gpu_names": ["NVIDIA H800"] * 8,
              "recipe_manifest": contract["long_canary"]["recipe_manifest"],
              "recipe_manifest_sha256": "long-fixture",
              "consumption": {"status": "consumption_verified", "rows": 1024, "optimizer_steps": 4},
              "terminal_record": {"image": contract["image"]},
              "saved_training_args": {"model": contract["model"], "per_device_train_batch_size": 1,
                                      "gradient_accumulation_steps": 32, "max_length": 16384, "packing": False}}
    return manifest, verified, canary, contract


@pytest.mark.parametrize("mutation", ["other_plan", "short_smoke", "other_image", "length", "budget",
                                      "partial_audit", "unique_rows", "other_fixture", "short_budget"])
def test_ready_rejects_incompatible_acceptance_even_when_each_status_is_green(mutation):
    manifest, verified, canary, contract = acceptances_fixture()
    check_acceptances(manifest, verified, canary, contract, "manifest")
    if mutation == "other_plan":
        verified["plan_sha256"] = "unrelated"
    elif mutation == "short_smoke":
        canary["status"] = "diagnostic_training_accepted"
    elif mutation == "other_image":
        canary["terminal_record"]["image"] = "another-image"
    elif mutation == "length":
        canary["saved_training_args"]["max_length"] = 8192
    elif mutation == "budget":
        manifest["arms"]["B_synth"]["optimizer_steps"] += 1
    elif mutation == "unique_rows":
        verified["arms"]["A_real_synth"]["unique_rows"] -= 1
    elif mutation == "other_fixture":
        canary["recipe_manifest_sha256"] = "short-fixture"
    elif mutation == "short_budget":
        canary["consumption"].update(rows=7680, optimizer_steps=30)
    else:
        verified["all_occurrence_keys_and_labels_verified"] = False
    with pytest.raises(ValueError):
        check_acceptances(manifest, verified, canary, contract, "manifest")


@pytest.mark.parametrize("mutation", ["image", "gpu", "model", "length", "dtype_bool"])
def test_saved_training_settings_are_checked_against_the_approved_contract(mutation):
    _, _, canary, contract = acceptances_fixture()
    check_training_settings(canary["saved_training_args"], canary["gpu_names"],
                            canary["terminal_record"], 8, contract)
    if mutation == "image":
        canary["terminal_record"]["image"] = "another-image"
    elif mutation == "gpu":
        canary["gpu_names"] = ["NVIDIA A100"] * 8
    elif mutation == "model":
        canary["saved_training_args"]["model"] = "/models/another"
    elif mutation == "length":
        canary["saved_training_args"]["max_length"] = 8192
    else:
        canary["saved_training_args"]["packing"] = 0
    with pytest.raises(ValueError):
        check_training_settings(canary["saved_training_args"], canary["gpu_names"],
                                canary["terminal_record"], 8, contract)


def test_long_diagnostic_binds_preselected_examples_and_budget():
    _, _, _, contract = acceptances_fixture()
    fixture = {"purpose": "long_sequence_and_task_diagnostic_only",
               "arms": {"canary": {"training_rows": 1024, "optimizer_steps": 4}},
               "original_examples": 2,
               "examples": [{"family": "synthetic", "element": "markdown", "actual_length": 12145},
                            {"family": "elements", "element": "table", "actual_length": 8000}]}
    path = Path(contract["long_canary"]["recipe_manifest"])
    check_long_fixture(fixture, path, "long-fixture", contract)
    short = copy.deepcopy(fixture)
    short["arms"]["canary"].update(training_rows=7680, optimizer_steps=30)
    with pytest.raises(ValueError, match="fixture and budget"):
        check_long_fixture(short, path, "long-fixture", contract)
    short = copy.deepcopy(fixture)
    short["examples"][0]["actual_length"] = 8000
    with pytest.raises(ValueError, match="length or task coverage"):
        check_long_fixture(short, path, "long-fixture", contract)
