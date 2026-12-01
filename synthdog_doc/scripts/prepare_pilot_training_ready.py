"""Bind completed data and long-sequence acceptance to a formal SFT contract."""
import argparse
import json
import os
from pathlib import Path

from pilot_verified_sft import acquire_producer_lock, file_sha

ARMS = ("A_real_synth", "B_synth", "C_synth_elements")


def argument_equal(value, expected):
    if expected in ("true", "false"):
        return type(value) is bool and value == (expected == "true")
    if type(value) in (int, float):
        try:
            return value == float(expected)
        except ValueError:
            return False
    return value == expected


def check_training_settings(saved_args, gpu_names, terminal, world, contract):
    if (world != contract['world_size'] or gpu_names != [contract['gpu_name']] * world or
            terminal['image'] != contract['image']):
        raise ValueError('training used a different topology, GPU or image')
    model = contract['model']
    if isinstance(model, dict):
        model = model['model']
    if (saved_args['model'] != model or saved_args['per_device_train_batch_size'] != 1 or
            saved_args['gradient_accumulation_steps'] != 256 // world):
        raise ValueError('training used a different model or batch')
    for flag, expected in contract['training_flags'].items():
        value = saved_args.get(flag.removeprefix('--'))
        if flag == '--deepspeed':
            if expected != 'zero2' or not isinstance(value, dict) or value.get('zero_optimization', {}).get('stage') != 2:
                raise ValueError('training used a different optimizer partition')
        elif not argument_equal(value, expected):
            raise ValueError(f'training used a different argument: {flag}')


def check_long_fixture(manifest, manifest_path, manifest_sha, contract):
    expected = contract['long_canary']
    budget = manifest['arms']['canary']
    examples = manifest.get('examples', [])
    if (manifest.get('purpose') != 'long_sequence_and_task_diagnostic_only' or
            manifest_sha != expected['recipe_manifest_sha256'] or
            manifest_path.resolve() != Path(expected['recipe_manifest']).resolve() or
            budget['training_rows'] != expected['training_rows'] or
            budget['optimizer_steps'] != expected['optimizer_steps'] or
            manifest.get('original_examples') != expected['original_examples'] or
            len(examples) != expected['original_examples']):
        raise ValueError('long diagnostic is not the preselected fixture and budget')
    maximum = max(row['actual_length'] for row in examples)
    families = sorted({(row['family'], row['element']) for row in examples})
    if (maximum != expected['max_actual_length'] or
            [list(value) for value in families] != expected['task_families']):
        raise ValueError('long diagnostic lacks the frozen length or task coverage')
    return {'original_examples': len(examples), 'max_actual_length': maximum, 'task_families': families}


def check_acceptances(manifest, verified, canary, contract, manifest_sha):
    if (manifest.get("status") != "frozen" or set(manifest["arms"]) != set(ARMS) or
            verified.get("status") != "recipe_files_verified" or
            verified["recipe_manifest_sha256"] != manifest_sha or
            verified["plan_sha256"] != manifest["database_sha256"] or
            set(verified["arms"]) != set(ARMS)):
        raise ValueError("final data acceptance is not for this complete recipe")
    if (verified.get("all_occurrence_keys_and_labels_verified") is not True or
            verified.get("all_frozen_file_hashes_verified") is not True or
            verified.get("image_samples_per_shard") != 8):
        raise ValueError("required final dataset verification is incomplete")
    for arm in ARMS:
        plan, observed = manifest["arms"][arm], verified["arms"][arm]
        rows, repeats, steps = (plan[key] for key in ("training_rows", "tail_repeats", "optimizer_steps"))
        if (any(type(value) is not int for value in (rows, repeats, steps)) or rows <= 0 or
                rows % 256 or not 0 <= repeats < 256 or rows != plan["unique_rows"] + repeats or
                steps != rows // 256 or observed["rows"] != rows or
                observed["tail_repeats"] != repeats or observed["optimizer_steps"] != steps or
                observed['unique_rows'] != plan['unique_rows'] or
                sum(plan['task_counts'].values()) != plan['unique_rows'] or
                observed["unique_task_counts"] != plan["task_counts"]):
            raise ValueError(f"final data budget is inconsistent: {arm}")
    world = contract["world_size"]
    diagnostic = contract['long_canary']
    if (canary.get('status') != 'long_canary_accepted' or world not in (8, 16, 32, 64) or
            canary['world_size'] != world or canary['recipe_manifest_sha256'] != diagnostic['recipe_manifest_sha256'] or
            Path(canary['recipe_manifest']).resolve() != Path(diagnostic['recipe_manifest']).resolve() or
            canary['consumption']['rows'] != diagnostic['training_rows'] or
            canary['consumption']['optimizer_steps'] != diagnostic['optimizer_steps'] or
            canary['consumption']['status'] != 'consumption_verified' or
            manifest['database_sha256'] != diagnostic['source_plan_sha256']):
        raise ValueError('long diagnostic is not the accepted preselected fixture and budget')
    check_training_settings(canary['saved_training_args'], canary['gpu_names'],
                            canary['terminal_record'], world, contract)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--long-canary", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--original-inference-run", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--producer-lock", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for name in ('recipe', 'verification', 'long_canary', 'contract', 'original_inference_run',
                 'runtime', 'producer_lock', 'out'):
        setattr(args, name, getattr(args, name).resolve())
    if not os.path.ismount("/mnt/wangbin02-jfs"):
        raise ValueError("JFS is not mounted")
    writer_lock = acquire_producer_lock(args.producer_lock)
    try:
        paths = {"manifest": args.recipe / "MANIFEST.json", "verification": args.verification,
                 "canary": args.long_canary, "contract": args.contract, "original": args.original_inference_run}
        hashes = {name: file_sha(path) for name, path in paths.items()}
        values = {name: json.loads(path.read_text()) for name, path in paths.items()}
        check_acceptances(values["manifest"], values["verification"], values["canary"],
                          values["contract"], hashes["manifest"])
        subject = values["original"]["subject"]
        contract = values["contract"]
        if subject["model"] != contract["model"] or not subject["files"]:
            raise ValueError("original inference does not identify the training initialization")
        # RUN.json pins model bytes before inference. Its purpose here is model
        # identity, not evidence of completed predictions or benchmark scores.
        fixture_path = Path(values['canary']['recipe_manifest'])
        check_long_fixture(json.loads(fixture_path.read_text()), fixture_path,
                           file_sha(fixture_path), contract)
        # The per-rank guard rechecks these full model hashes after allocation.
        runtime_manifest = json.loads((args.runtime / "MANIFEST.json").read_text())
        if runtime_manifest["status"] != "frozen":
            raise ValueError("training code snapshot is not frozen")
        runtime_files = runtime_manifest["files"]
        if set(runtime_files) != {"pilot_verified_sft.py", "pilot_sft.py", "sab_sft.py"}:
            raise ValueError("training code snapshot is incomplete")
        if any(file_sha(args.runtime / name) != sha for name, sha in runtime_files.items()):
            raise ValueError("training code snapshot changed")
        if any(file_sha(path) != hashes[name] for name, path in paths.items()):
            raise ValueError("training acceptance evidence changed while binding")
        report = {"status": "training_ready", "world_size": contract["world_size"],
                  "recipe_manifest": str(paths["manifest"]), "recipe_manifest_sha256": hashes["manifest"],
                  "recipe_verification": str(args.verification), "recipe_verification_sha256": hashes["verification"],
                  "long_canary_acceptance": str(args.long_canary), "long_canary_acceptance_sha256": hashes["canary"],
                  "runtime_files": runtime_files, "producer_writer_lock": str(args.producer_lock),
                  "training_flags": contract["training_flags"], "model": subject,
                  "checkpoint_root": contract["checkpoint_root"], "image": contract["image"],
                  "gpu_name": contract["gpu_name"], "training_contract_sha256": hashes["contract"],
                  "original_inference_identity_sha256": hashes["original"], "code_sha256": file_sha(__file__)}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as stream:
            stream.write(json.dumps(report, ensure_ascii=False, indent=2))
        print(json.dumps({"status": report["status"], "path": str(args.out), "sha256": file_sha(args.out)}))
    finally:
        writer_lock.close()


if __name__ == "__main__":
    main()
