"""Complete the authorized A-D development comparison with persisted progress."""

import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
BASE = HERE / "style_module_v2/text_audio_pilot"
PYTHON = str(HERE.parents[2] / "ACE-Step-1.5/.venv/bin/python")
CONNECT = "/cfs/cfs-h80qwxi5/kkszhang/ssh_keys/connect.sh"
KEY = "/cfs/cfs-h80qwxi5/kkszhang/ssh_keys/id_ed25519"


def state(stage, **extra):
    value = {"stage": stage, "updated_unix": time.time(), **extra}
    (BASE / "controller_status.json").write_text(json.dumps(value, ensure_ascii=False, indent=2))
    print(json.dumps(value, ensure_ascii=False), flush=True)


def run(command, label):
    with (BASE / "logs" / (label + ".log")).open("a") as log:
        subprocess.run(command, cwd=HERE, stdout=log, stderr=subprocess.STDOUT, check=True)


def wait_for(paths, failed=(), timeout=3600):
    start = time.monotonic()
    while not all(path.exists() for path in paths):
        if any(path.exists() for path in failed):
            raise RuntimeError("A stage failure flag is present; inspect its CFS log")
        if time.monotonic() - start > timeout:
            raise TimeoutError("Stage completion timeout; no unfinished stage is treated as complete")
        time.sleep(5)


def remote(machine, shard_base, stage):
    cmd = ("python3 -c 'import subprocess,pathlib; "
           f"root=pathlib.Path(\"{HERE}\"); "
           f"log=open(root/\"style_module_v2/text_audio_pilot/logs/{machine}_{stage}_launched.log\",\"a\"); "
           f"p=subprocess.Popen([\"bash\",str(root/\"run_text_audio_remote.sh\"),\"{machine}\",\"{shard_base}\",\"{stage}\"],"
           "cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True); print(p.pid)' ")
    if machine == "local":
        command = ["ssh", "-F", "/dev/null", "-i", KEY, "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=5",
            "-p", "60000", "kkszhang@11.220.52.118", cmd]
    else:
        command = ["bash", CONNECT, machine, cmd]
    subprocess.run(command, check=True)


def main():
    try:
        state("waiting_for_full_reference_descriptions_and_features")
        wait_for([BASE / "done_describe_local.flag", BASE / "done_describe_m2.flag",
                  BASE / "done_features_m1.flag"],
                 [BASE / "failed_describe_local.flag", BASE / "failed_describe_m2.flag", BASE / "failed_features_m1.flag"])
        plan = json.loads((BASE / "plan.json").read_text())
        if not all(Path(r["description"]).is_file() and Path(r["music_features"]).is_file() for r in plan["rows"]):
            raise RuntimeError("Some reference directions remain incomplete")
        state("building_neutral_ACE_and_detailed_text_caches")
        remote("local", 0, "cache")
        remote("m2", 4, "cache")
        wait_for([BASE / "done_cache_local.flag", BASE / "done_cache_m2.flag"],
                 [BASE / "failed_cache_local.flag", BASE / "failed_cache_m2.flag"])
        for mode in ["text_adapter", "music_adapter"]:
            state("training_" + mode, steps=64, world_size=4)
            run(["bash", str(HERE / "run_style_training_remote.sh"), mode, "--base-dir", str(BASE)], mode + "_training")
            result = json.loads((BASE / "training" / mode / "training_result.json").read_text())
            if result["state"] != "completed" or result["steps"] != 64:
                raise RuntimeError("Training completion mismatch")
        state("preparing_matched_32_output_generation")
        run([PYTHON, str(HERE / "run_text_audio_comparison.py"), "generation-plan"], "generation_plan")
        remote("local", 0, "generate")
        remote("m2", 4, "generate")
        state("generating_32_outputs")
        wait_for([BASE / "done_generate_local.flag", BASE / "done_generate_m2.flag"],
                 [BASE / "failed_generate_local.flag", BASE / "failed_generate_m2.flag"])
        run([PYTHON, str(HERE / "run_text_audio_comparison.py"), "generate", "--merge"], "generation_merge")
        state("independent_scoring_32_outputs")
        output = BASE / "generation"
        # Scoring starts after generators release their model memory.
        remote_score_cmd = ("python3 -c 'import subprocess,pathlib; "
            f"root=pathlib.Path(\"{HERE}\"); "
            "log=open(root/\"style_module_v2/text_audio_pilot/logs/m2_scoring_controller.log\",\"a\"); "
            f"p=subprocess.Popen([\"{PYTHON}\",str(root/\"run_text_audio_controller.py\"),\"--score-machine\",\"m2\"],"
            "cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True); print(p.pid)' ")
        subprocess.run(["bash", CONNECT, "m2", remote_score_cmd], check=True)
        local_score_cmd = ("python3 -c 'import subprocess,pathlib; "
            f"root=pathlib.Path(\"{HERE}\"); "
            "log=open(root/\"style_module_v2/text_audio_pilot/logs/local_scoring_controller.log\",\"a\"); "
            f"p=subprocess.Popen([\"{PYTHON}\",str(root/\"run_text_audio_controller.py\"),\"--score-machine\",\"local\"],"
            "cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True); print(p.pid)' ")
        subprocess.run(["ssh", "-F", "/dev/null", "-i", KEY, "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR", "-p", "60000",
            "kkszhang@11.220.52.118", local_score_cmd], check=True)
        wait_for([output / "done_acoustic_local.flag", output / "done_acoustic_m2.flag"],
                 [output / "failed_asr_local.flag", output / "failed_asr_m2.flag",
                  output / "failed_acoustic_local.flag", output / "failed_acoustic_m2.flag"])
        run([PYTHON, str(HERE / "summarize_style_pilot.py"), "--output-dir", str(output), "--full-windows"], "objective_summary")
        state("complete", generated_audio=32, trained_arms=2, E="deferred",
              result="generation/objective_full_windows.json", scope="development_not_final_test")
    except Exception as error:
        state("failed", error_type=type(error).__name__, message=str(error))
        raise


def score(machine):
    output = BASE / "generation"
    base = 0 if machine == "local" else 4
    try:
        run(["bash", str(HERE / "run_scoring_remote.sh"), machine, str(base), str(output), "asr"], machine + "_asr_controller")
        processes = []
        logs = []
        for gpu in range(4):
            shard = base + gpu
            log = (BASE / "logs" / f"{machine}_acoustic_{shard}.log").open("a")
            logs.append(log)
            processes.append(subprocess.Popen([PYTHON, str(HERE / "score_style_reference.py"),
                "--output-dir", str(output), "--device", f"cuda:{gpu}",
                "--shard-index", str(shard), "--full-windows"], cwd=HERE, stdout=log, stderr=subprocess.STDOUT))
        results = [p.wait() for p in processes]
        for log in logs:
            log.close()
        if any(results):
            raise RuntimeError("Acoustic scorer failed")
        (output / f"done_acoustic_{machine}.flag").touch()
    except Exception:
        (output / f"failed_acoustic_{machine}.flag").touch()
        raise


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--score-machine":
        score(sys.argv[2])
    else:
        main()
