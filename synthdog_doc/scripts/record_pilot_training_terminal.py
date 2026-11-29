"""Record a training rjob's actual terminal state from the workspace."""
import argparse
import datetime
import json
import re
import subprocess
from pathlib import Path

from accept_pilot_training import check_terminal


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--client-log", type=Path, required=True)
    parser.add_argument("--client-exit", type=Path, required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    text = args.client_log.read_text(errors="replace")
    jobs = set(re.findall(r"\brjob=(?:shai-core/)?(ws-[a-z0-9-]+)", text))
    runs = set(re.findall(r"==> run dir: (/data/train-runs/[^\s]+)", text))
    if len(jobs) != 1 or len(runs) != 1:
        raise ValueError("client log must identify exactly one job and run directory")
    job, run = jobs.pop(), Path(runs.pop())
    if not run.name.startswith(args.experiment + "-"):
        raise ValueError("client log belongs to a different experiment")
    result = subprocess.run(["brainctl", "get", "rjob", job, "-n", "shai-core", "-o", "json"],
                            text=True, capture_output=True, timeout=30, check=True)
    observed = json.loads(result.stdout)
    containers = observed["spec"]["taskSpecs"]["worker"]["template"]["spec"]["containers"]
    record = {"observed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(), "rjob": job,
              "run_dir": str(run), "client_exit": int(args.client_exit.read_text()),
              "command": observed["metadata"]["annotations"]["workspace.brainpp.cn/command"],
              "image": next(value["image"] for value in containers if value["name"] == "worker"),
              "status": observed["status"]}
    check_terminal(record, run, args.world_size)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        stream.write(json.dumps(record, indent=2))
    print(json.dumps({"rjob": job, "run_dir": str(run), "phase": record["status"]["phase"]}))


if __name__ == "__main__":
    main()
