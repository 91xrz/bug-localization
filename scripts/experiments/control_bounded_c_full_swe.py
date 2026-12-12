"""Durably continue the frozen full-SWE run once CPU preparation finishes."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments")]
from run_bounded_c_full_swe import save
from bug_localization.snapshot import sha256_file


def control(output):
    with (output / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        def status(stage, **extra):
            save(output / "controller_status.json", dict(stage=stage, pid=os.getpid(),
                 updated_unix=time.time(), controller_sha256=sha256_file(Path(__file__)), **extra))
        try:
            status("waiting_for_preparation")
            while not (output / "preparation.json").exists():
                if (output / "error.json").exists():
                    raise ValueError("Preparation reported an error; inspect error.json before resuming")
                time.sleep(5)
            protocol = json.loads((output / "protocol.json").read_text())
            config = protocol["config"]
            environment = os.environ.copy()
            environment.update(CUDA_VISIBLE_DEVICES=str(config["physical_gpu"]),
                               OMP_NUM_THREADS=str(config["cpu_threads"]),
                               MKL_NUM_THREADS=str(config["cpu_threads"]), TOKENIZERS_PARALLELISM="false")
            for action in ("run", "evaluate"):
                status("scoring" if action == "run" else "evaluating")
                with (output / (action + ".log")).open("a") as log:
                    result = subprocess.run([sys.executable, "-u", str(ROOT / "scripts/experiments/run_bounded_c_full_swe.py"),
                                             action, "--output", str(output)], cwd=ROOT, env=environment,
                                            stdout=log, stderr=subprocess.STDOUT)
                if result.returncode:
                    raise RuntimeError(f"{action} stopped with exit status {result.returncode}; inspect {action}.log")
            verified = json.loads((output / "verification.json").read_text())
            if verified["status"] != "passed" or verified["reports"] != 2294:
                raise ValueError("Full evaluation verification did not pass")
            status("complete", verification_sha256=sha256_file(output / "verification.json"))
        except Exception:
            status("failed", traceback=traceback.format_exc())
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    control(parser.parse_args().output.resolve())
