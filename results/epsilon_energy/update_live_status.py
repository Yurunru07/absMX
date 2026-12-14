"""Publish experiment progress from GPU job checkpoints and tmux state."""
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

root = Path(__file__).resolve().parent
sessions = ("absmx-epsilon-energy", "absmx-epsilon-followup", "absmx-epsilon-watch")
def completed_energies():
    path = root / "admission_counts.jsonl"
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text().splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue  # A checkpoint may still be flushing to disk.
        keys.add((record["model"], record["prompt"], record["output"], record["epsilon"]))
    return keys

while True:
    active = [
        session for session in sessions
        if subprocess.run(["tmux", "has-session", "-t", f"={session}"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    ]
    energy = completed_energies()
    ppl = sum(1 for path in (root / "ppl").glob("opt-*_eps*.json") if path.is_file())
    verified = (root / "sweep_status.json").exists()
    state = "passed" if verified else ("running" if active else "needs_inspection")
    phase = "finished" if verified else ("ppl" if len(energy) == 120 else "energy")
    status = {
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "status": state, "phase": phase, "energy_completed": len(energy),
        "energy_total": 120, "ppl_completed": ppl, "ppl_total": 72, "active_sessions": active,
    }
    temporary = root / "live_status.json.part"
    temporary.write_text(json.dumps(status, indent=2) + "\n")
    temporary.replace(root / "live_status.json")
    if state != "running":
        break
    time.sleep(30)
