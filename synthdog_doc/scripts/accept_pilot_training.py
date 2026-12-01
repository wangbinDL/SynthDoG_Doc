"""Accept a finished run only after platform, sample and checkpoint checks agree.

Execute on a CPU worker with JFS. The host records the actual rjob terminal
state and client exit code; this script binds that record to the run directory.
It does not submit jobs, stop workers, or choose between multiple checkpoints.
"""
import argparse
import json
import math
import os
import re
import shlex
import shutil
import struct
import tempfile
from pathlib import Path

from verify_pilot_consumption import (
    expected_from_fixture, expected_from_plan, file_sha, verify,
)
from prepare_pilot_training_ready import check_long_fixture, check_training_settings

ARMS = ("A_real_synth", "B_synth", "C_synth_elements")


def check_terminal(record, run_dir, world):
    if record["client_exit"] != 0 or Path(record["run_dir"]).resolve() != run_dir.resolve():
        raise ValueError("client completion is not for this successful run")
    command = shlex.split(record['command'])
    if (len(command) != 2 or command[0] != 'bash' or
            Path(command[1]).resolve() != (run_dir / 'run.sh').resolve()):
        raise ValueError("platform record is for a different worker entry")
    status = record["status"]
    task = status.get("taskStatuses", {}).get("worker", {})
    if (status.get("phase") != "Succeeded" or task.get("succeeded", 0) != world // 8 or
            any(task.get(key, 0) for key in ("active", "failed", "pending"))):
        raise ValueError("all requested training replicas must have succeeded")


def inspect_checkpoint(checkpoint, steps):
    state_path = checkpoint / "trainer_state.json"
    state = json.loads(state_path.read_text())
    args = json.loads((checkpoint / "args.json").read_text())
    if state.get("global_step") != steps or state.get("max_steps") != steps or args.get("max_steps") != steps:
        raise ValueError("saved checkpoint is not the final optimizer step")
    if Path(args["output_dir"]).resolve() != checkpoint.parent.resolve():
        raise ValueError("saved trainer output directory does not match checkpoint")
    for row in state.get("log_history", []):
        for key in ("loss", "grad_norm", "train_loss"):
            if key in row and not math.isfinite(float(row[key])):
                raise ValueError(f"nonfinite saved training metric: {key}")
    index_path = checkpoint / "model.safetensors.index.json"
    weight_map = json.loads(index_path.read_text())["weight_map"]
    if not weight_map:
        raise ValueError("empty checkpoint index")
    tensors_seen, files = set(), {}
    for name in sorted(set(weight_map.values())):
        if Path(name).name != name:
            raise ValueError("checkpoint index must reference local shard filenames")
        path = checkpoint / name
        with path.open("rb") as stream:
            size = struct.unpack("<Q", stream.read(8))[0]
            if not 2 <= size < 100_000_000:
                raise ValueError("invalid safetensors header length")
            header = json.loads(stream.read(size))
        tensors = {key: value for key, value in header.items() if key != "__metadata__"}
        if not tensors or set(tensors) != {key for key, value in weight_map.items() if value == name}:
            raise ValueError("checkpoint index and shard header disagree")
        if tensors_seen.intersection(tensors):
            raise ValueError("repeated tensors across checkpoint shards")
        tensors_seen.update(tensors)
        cursor = 0
        for start, end in sorted(tuple(value["data_offsets"]) for value in tensors.values()):
            if start != cursor or end < start:
                raise ValueError("checkpoint tensor offsets are incomplete or overlapping")
            cursor = end
        if path.stat().st_size != 8 + size + cursor:
            raise ValueError("checkpoint shard payload length differs from header")
        files[name] = {"bytes": path.stat().st_size, "sha256": file_sha(path)}
    if tensors_seen != set(weight_map):
        raise ValueError("checkpoint tensor population differs from index")
    required = ("config.json", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json",
                "args.json", "trainer_state.json", "model.safetensors.index.json")
    metadata = {name: file_sha(checkpoint / name) for name in required}
    for name in ("generation_config.json", "chat_template.jinja", "chat_template.json"):
        if (checkpoint / name).is_file():
            metadata[name] = file_sha(checkpoint / name)
    return {"status": "checkpoint_verified", "checkpoint": str(checkpoint),
            "global_step": steps, "tensor_count": len(tensors_seen), "files": files,
            "metadata_sha256": metadata,
            "limitation": "Headers, index, file lengths and full-file hashes; inference loading is checked separately."}, args


def verify_input_guards(folder, ready, arm, world, recipe_manifest, recipe_sha):
    ready_path = Path(ready)
    ready_sha = file_sha(ready_path)
    contract = json.loads(ready_path.read_text())
    if contract.get('status') != 'training_ready' or contract['world_size'] != world:
        raise ValueError('formal training did not use an accepted topology')
    if (Path(contract["recipe_manifest"]).resolve() != recipe_manifest.resolve() or
            contract["recipe_manifest_sha256"] != recipe_sha):
        raise ValueError("consumption plan differs from the training input contract")
    manifest = json.loads(Path(contract["recipe_manifest"]).read_text())
    expected_files = {item["path"]: item for item in manifest["arms"][arm]["files"]}
    actual_files, actual_models = {}, {}
    paths = list(folder.glob("input_guard.rank*.json"))
    if len(paths) != world:
        raise ValueError("missing or extra input guard evidence")
    for rank in range(world):
        value = json.loads((folder / f"input_guard.rank{rank}.json").read_text())
        if (value["rank"] != rank or value["world_size"] != world or value["arm"] != arm or
                value["status"] != "rank_inputs_verified" or value["training_ready_sha256"] != ready_sha or
                value["recipe_manifest_sha256"] != contract["recipe_manifest_sha256"] or
                value["recipe_verification_sha256"] != contract["recipe_verification_sha256"]):
            raise ValueError("training rank used a different input contract")
        for item in value["files"]:
            if item["path"] in actual_files:
                raise ValueError("training file checked by multiple ranks")
            actual_files[item["path"]] = item
        for name, sha in value["model_files"].items():
            if name in actual_models:
                raise ValueError("model file checked by multiple ranks")
            actual_models[name] = sha
    projected = {name: {key: value[key] for key in ("path", "bytes", "sha256")}
                 for name, value in expected_files.items()}
    if actual_files != projected or actual_models != contract["model"]["files"]:
        raise ValueError("distributed input guards did not cover the frozen inputs exactly")
    return ready_sha


def verify_resume_evidence(checkpoint_root, consumption_folder, ready, saved_args):
    """Bind inherited samples to the checkpoint actually restored by every rank."""
    from pilot_resume import pinned_json

    spec_sha = ready.get('resume_spec_sha256')
    if not spec_sha:
        if saved_args.get('resume_from_checkpoint'):
            raise ValueError('resume requires a pinned consumption contract')
        return None
    spec = pinned_json(ready['resume_spec'], spec_sha)
    world, step, total = spec['world_size'], spec['step'], spec['max_steps']
    if (spec['status'] != 'resume_ready' or world != ready['world_size'] or
            spec['recipe_manifest_sha256'] != ready['recipe_manifest_sha256'] or
            saved_args.get('resume_from_checkpoint') != spec['checkpoint'] or
            saved_args.get('resume_only_model') is not False or
            saved_args.get('ignore_data_skip') is not False or saved_args.get('max_steps') != total):
        raise ValueError('saved resume arguments differ from the pinned trajectory')
    prefix = pinned_json(spec['prefix_report'], spec['prefix_report_sha256'])
    audited = pinned_json(spec['checkpoint_report'], spec['checkpoint_report_sha256'])
    if (prefix['checkpoint_step'] != step or prefix['world_size'] != world or
            prefix['rows'] != step * 256 or
            audited['checkpoint'] != spec['checkpoint'] or audited['step'] != step or
            audited['world_size'] != world):
        raise ValueError('resume audit belongs to another checkpoint')
    checked_files = []
    for rank in range(world):
        old = next(row for row in prefix['ranks'] if row['rank'] == rank)
        def read(name):
            return json.loads((consumption_folder / f'{name}.rank{rank}.json').read_text())
        segment, skipped, restored, rng, consumed = map(read, ('segment', 'skip', 'restored', 'rng', 'consumption'))
        guard = json.loads((checkpoint_root / f'input_guard.rank{rank}.json').read_text())
        optimizer_name = f'global_step{step}/bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt'
        if (segment['spec_sha256'] != spec_sha or segment['checkpoint'] != spec['checkpoint'] or
                segment['prefix'] != old or segment['valid_old_steps'] != [0, step] or
                segment['new_steps'] != [step, total] or
                skipped['status'] != 'encoded_prefix_skipped_once' or
                skipped['rows'] != step * (256 // world) or skipped['prefix_sha256'] != old['prefix_sha256'] or
                restored['status'] != 'optimizer_master_weights_scheduler_restored' or
                restored['step'] != step or restored['global_samples'] != step * 256 or
                restored['world_size'] != world or
                restored.get('online_model_tensors_exact') != 724 or
                restored['optimizer_file_sha256'] != audited['files'][optimizer_name]['sha256'] or
                rng['status'] != 'rng_restored_before_resumed_update' or rng['step'] != step or
                rng['rank'] != rank or rng['checkpoint'] != spec['checkpoint'] or
                guard['resume_spec_sha256'] != spec_sha or guard['resume_step'] != step or
                consumed['resume_spec_sha256'] != spec_sha or
                consumed['inherited_rows'] != step * (256 // world) or
                consumed['new_rows'] != (total - step) * (256 // world)):
            raise ValueError(f'actual resume evidence differs on rank {rank}')
        checked_files.extend(guard['resume_checkpoint_files'])
    if len(checked_files) != len(set(checked_files)) or set(checked_files) != set(audited['files']):
        raise ValueError('resume guards did not verify every checkpoint file exactly once')
    return {'status': 'same_world_resume_verified', 'checkpoint': spec['checkpoint'],
            'spec_sha256': spec_sha, 'world_size': world, 'inherited_steps': step,
            'new_steps': total - step, 'inherited_rows': step * 256,
            'new_rows': (total - step) * 256, 'total_rows': total * 256}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--world-size", type=int, required=True)
    parser.add_argument("--terminal-record", type=Path, required=True)
    parser.add_argument("--training-ready", type=Path)
    parser.add_argument('--training-contract', type=Path)
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.run_dir, args.recipe = args.run_dir.resolve(), args.recipe.resolve()
    if not os.path.ismount("/mnt/wangbin02-jfs") or args.world_size not in (8, 16, 32, 64):
        raise ValueError("a mounted JFS and a supported whole-node topology are required")
    terminal = json.loads(args.terminal_record.read_text())
    check_terminal(terminal, args.run_dir, args.world_size)
    manifest_path = args.recipe / "MANIFEST.json"
    manifest_sha = file_sha(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if manifest["status"] != "frozen":
        raise ValueError("training recipe was not frozen")
    recipe = manifest["arms"][args.arm]
    fixture = None
    if args.diagnostic and manifest.get('purpose') == 'long_sequence_and_task_diagnostic_only':
        if args.training_contract is None:
            raise ValueError('long diagnostic requires its preselected training contract')
        fixture = check_long_fixture(manifest, manifest_path, manifest_sha,
                                     json.loads(args.training_contract.read_text()))
    checkpoint_root = Path((args.run_dir / "CKPT_DIR").read_text().strip()).resolve()
    if not checkpoint_root.is_relative_to(Path('/mnt/wangbin02-jfs').resolve()):
        raise ValueError("checkpoint root must remain on JFS")
    versions = [path for path in checkpoint_root.glob('v*') if path.is_dir()]
    if len(versions) != 1 or not (versions[0].name == 'v0' or versions[0].name.startswith('v0-')):
        raise ValueError('a fresh training run must have one v0 directory')
    candidates = sorted(checkpoint_root.glob(f"v*/checkpoint-{recipe['optimizer_steps']}"))
    if len(candidates) != 1:
        raise ValueError(f"expected one final checkpoint, found {len(candidates)}")
    checkpoint = candidates[0]
    log = (args.run_dir / "train.rank0.log").read_text(errors="replace")
    recorded = re.findall(r"last_model_checkpoint: ([^\s'\"]+)", log)
    if not recorded or recorded[-1] != str(checkpoint):
        raise ValueError("trainer did not record this final checkpoint as saved")
    integrity, saved_args = inspect_checkpoint(checkpoint, recipe["optimizer_steps"])
    gpu_names = []
    for node in range(args.world_size // 8):
        node_log = (args.run_dir / f"train.rank{node}.log").read_text(errors="replace")
        names = re.findall(r"^\d+, (NVIDIA [^,]+), [^\n]+$", node_log, re.MULTILINE)
        if len(names) != 8:
            raise ValueError("training hardware log is not one complete eight-GPU node")
        gpu_names.extend(names)
    if (saved_args["per_device_train_batch_size"] != 1 or
            saved_args["gradient_accumulation_steps"] != 256 // args.world_size):
        raise ValueError("saved training arguments do not preserve GBS256")
    with tempfile.TemporaryDirectory(prefix="sdd-accept-", dir="/dev/shm") as temporary:
        temporary = Path(temporary)
        if args.diagnostic:
            if manifest.get("purpose") not in ("diagnostic_smoke_only", "long_sequence_and_task_diagnostic_only"):
                raise ValueError("only a diagnostic fixture may use fixture consumption")
            expected = expected_from_fixture(args.recipe)
            plan_sha = None
        else:
            if args.arm not in ARMS or args.training_ready is None:
                raise ValueError("formal training acceptance requires its readiness contract")
            plan = temporary / "PLAN.sqlite"
            shutil.copyfile(args.recipe / "PLAN.sqlite", plan)
            plan_sha = file_sha(plan)
            if plan_sha != manifest["database_sha256"]:
                raise ValueError("frozen training plan changed")
            expected = expected_from_plan(plan, ARMS.index(args.arm))
        consumption = verify(expected, checkpoint.parent / "consumption", recipe["training_rows"],
                             recipe["optimizer_steps"], args.world_size, temporary / "observed.sqlite")
    ready_sha, resume_evidence = None, None
    if not args.diagnostic:
        ready_sha = verify_input_guards(checkpoint_root, args.training_ready, args.arm, args.world_size,
                                       manifest_path, manifest_sha)
        ready = json.loads(args.training_ready.read_text())
        check_training_settings(saved_args, gpu_names, terminal, args.world_size, ready)
        if not checkpoint_root.is_relative_to(Path(ready['checkpoint_root']).resolve()):
            raise ValueError('final checkpoint is outside the approved checkpoint root')
        expected_dataset = str(args.recipe / args.arm / 'part-0000.parquet')
        if saved_args['dataset'] != [expected_dataset]:
            raise ValueError('saved training arguments identify a different dataset')
        resume_evidence = verify_resume_evidence(checkpoint_root, checkpoint.parent / 'consumption',
                                                ready, saved_args)
    if file_sha(manifest_path) != manifest_sha:
        raise ValueError("recipe changed during training acceptance")
    status = "training_accepted"
    if args.diagnostic:
        status = ("long_canary_accepted" if manifest["purpose"] == "long_sequence_and_task_diagnostic_only"
                  else "diagnostic_training_accepted")
    report = {"status": status, "run_dir": str(args.run_dir), "checkpoint": str(checkpoint),
              "checkpoint_root": str(checkpoint_root), "arm": args.arm, "world_size": args.world_size,
              "recipe_manifest": str(manifest_path), "recipe_manifest_sha256": manifest_sha,
              "plan_sha256": plan_sha, "training_ready_sha256": ready_sha,
              "terminal_record": terminal, "consumption": consumption, "checkpoint_integrity": integrity,
              "saved_training_args": saved_args, "gpu_names": gpu_names,
              'diagnostic_fixture': fixture, "code_sha256": file_sha(__file__)}
    if resume_evidence is not None:
        report['resume'] = resume_evidence
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        stream.write(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({key: report[key] for key in ("status", "checkpoint", "arm", "world_size")}))


if __name__ == "__main__":
    main()
