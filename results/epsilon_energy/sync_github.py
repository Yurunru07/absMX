"""Publish complete experiment checkpoints to the public results repository."""
from __future__ import annotations

import csv
import io
import json
import math
import os
import shlex
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
PROJECT = SOURCE.parents[1]
REPO = Path("/data/coding/absMX_results_upload.algSXpH8")
TARGET = Path("results/epsilon_energy")
REMOTE = "git@github.com:Yurunru07/absMX.git"
sys.path.insert(0, str(PROJECT / "scripts/current"))

from collect_attention_energy import DEFAULT_EPSILONS, LENGTHS, MODELS, load_config, sweep_rows

ENERGY_KEYS = {(model, *length, epsilon) for model in MODELS for length in LENGTHS
               for epsilon in DEFAULT_EPSILONS}
PPL_KEYS = {key for key in ENERGY_KEYS if key[0] in MODELS[:3]}
SSH_DIR = Path.home() / ".ssh"
ENV = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_SSH_COMMAND=shlex.join([
    "ssh", "-F", "/dev/null", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
    "-o", "IdentityAgent=none", "-o", "IdentitiesOnly=yes",
    "-o", "StrictHostKeyChecking=yes", "-o",
    f"UserKnownHostsFile={SSH_DIR / 'absmx_github_known_hosts'}",
    "-i", str(SSH_DIR / "absmx_github_deploy"),
]))


def git(*args):
    result = subprocess.run(["git", *args], cwd=REPO, env=ENV,
                            capture_output=True, text=True, timeout=25)
    if result.returncode:
        raise RuntimeError(f"git {args[0]} failed: {result.stderr.strip() or result.stdout.strip()}")
    return result.stdout.strip()


def allowed(path):
    return path in {
        str(TARGET / name) for name in (
            "admission_counts.jsonl", "01_efda_energy.csv",
            "01_efda_ppl_by_length.csv", "progress.json",
        )
    }


def log(message):
    print(f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] {message}", flush=True)


def csv_bytes(rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8-sig")


def checkpoints():
    grouped = defaultdict(dict)
    with (SOURCE / "admission_counts.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.endswith("\n"):
                break
            row = json.loads(line)
            group = (row["model"], row["prompt"], row["output"])
            key = (*group, row["epsilon"])
            if key not in ENERGY_KEYS or row["epsilon"] in grouped[group]:
                raise ValueError(f"Invalid or duplicate admission key {key}")
            grouped[group][row["epsilon"]] = row
    energy = {key: grouped[key] for key in sorted(grouped)
              if set(grouped[key]) == set(DEFAULT_EPSILONS)}
    ppl = {}
    for path in sorted((SOURCE / "ppl").glob("opt-*_eps*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        group = (row["model"], row["prompt_tokens"], row["output_tokens"])
        key = (*group, row["epsilon"])
        if (key not in PPL_KEYS or key in ppl or group not in energy
                or row["samples"] != 4 or row["prediction_tokens"] != 4 * group[2]
                or not math.isfinite(row["ppl"]) or row["ppl"] <= 0
                or row["offsets"] != energy[group][row["epsilon"]]["offsets"]):
            raise ValueError(f"Invalid or unpaired PPL checkpoint {path.name}")
        ppl[key] = row
    return energy, ppl


def snapshot(energy, ppl, verified):
    completed = sum(len(points) for points in energy.values())
    if verified and (completed != len(ENERGY_KEYS) or len(ppl) != len(PPL_KEYS)):
        raise ValueError("Local verification disagrees with the checkpoint counts")
    status = {"status": "passed" if verified else "in_progress",
              "energy_completed": completed, "energy_total": len(ENERGY_KEYS),
              "ppl_completed": len(ppl), "ppl_total": len(PPL_KEYS)}
    config = load_config(PROJECT / "configs/review_candidates/revision_epsilon_energy.yaml")
    raw = (json.dumps(points[e], ensure_ascii=False, allow_nan=False)
           for points in energy.values() for e in DEFAULT_EPSILONS)
    files = {
        "progress.json": (json.dumps(status, indent=2) + "\n").encode(),
        "admission_counts.jsonl": "".join(line + "\n" for line in raw).encode(),
        "01_efda_energy.csv": csv_bytes(sweep_rows(config, energy)),
    }
    if ppl:
        files["01_efda_ppl_by_length.csv"] = csv_bytes([ppl[key] for key in sorted(ppl)])
    return status, files


def publish(status, files, last_published):
    if git("status", "--porcelain"):
        raise RuntimeError("The results checkout has uncommitted changes")
    local = git("rev-parse", "HEAD")
    same = all((REPO / TARGET / name).is_file()
               and (REPO / TARGET / name).read_bytes() == content
               for name, content in files.items())
    if same and local == last_published:
        return local
    git("fetch", "--no-tags", REMOTE, "refs/heads/main")
    upstream = git("rev-parse", "FETCH_HEAD")
    if upstream != local:
        base = git("merge-base", local, upstream)
        if base == local:
            git("merge", "--ff-only", upstream)
        elif base == upstream:
            for commit in git("rev-list", f"{upstream}..{local}").splitlines():
                paths = git("diff-tree", "--no-commit-id", "--name-only", "-r", commit).splitlines()
                if not paths or not all(allowed(path) for path in paths):
                    raise RuntimeError("Pending commit contains files outside the results allowlist")
        else:
            raise RuntimeError("Remote main diverged from pending results; inspection required")
    status_path = REPO / TARGET / "progress.json"
    if status_path.exists():
        old_status = json.loads(status_path.read_text(encoding="utf-8"))
        if any(status[key] < old_status[key] for key in ("energy_completed", "ppl_completed")):
            raise ValueError("Current checkpoint counts precede the previous commit")
    paths = []
    (REPO / TARGET).mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        relative = str(TARGET / name)
        if not allowed(relative):
            raise ValueError(f"Path outside results allowlist: {relative}")
        path = REPO / relative
        if not path.exists() or path.read_bytes() != content:
            path.write_bytes(content)
            paths.append(relative)
    if paths:
        git("add", "--", *paths)
        staged = git("diff", "--cached", "--name-only").splitlines()
        if set(staged) != set(paths):
            raise RuntimeError("Staged files differ from the computed results")
        git("-c", "core.hooksPath=/dev/null", "commit", "-m",
            f"Update epsilon sweep: {status['energy_completed']}/120 energy, {status['ppl_completed']}/72 PPL")
    local = git("rev-parse", "HEAD")
    if local != upstream:
        git("push", "--porcelain", REMOTE, "HEAD:refs/heads/main")
    remote = git("ls-remote", REMOTE, "refs/heads/main")
    if remote.split() != [local, "refs/heads/main"]:
        raise RuntimeError("Remote main does not match the results commit")
    log(f"Verified GitHub main {local[:7]}: {status['energy_completed']}/120 energy, {status['ppl_completed']}/72 PPL")
    return local


def main():
    last_published = None
    previous = None
    while True:
        try:
            energy, ppl = checkpoints()
            verified = (SOURCE / "sweep_status.json").is_file()
            counts = (sum(len(group) for group in energy.values()), len(ppl), verified)
            if counts != previous:
                status, files = snapshot(energy, ppl, verified)
                last_published = publish(status, files, last_published)
                previous = counts
            if verified:
                return
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
            log(f"Sync will retry: {error}")
        time.sleep(60)


if __name__ == "__main__":
    main()
