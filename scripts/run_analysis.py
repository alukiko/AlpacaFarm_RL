"""Rebuild results/ for both series from saved inputs with the standard library."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# This list deliberately excludes collectors, which might contact live models.
ANALYSES = (
    "analyze_pilot.py",
    "analyze_trials.py",
    "analyze_seed_panel.py",
    "analyze_panel.py",
    "analyze_reliability.py",
    "analyze_router_reliability.py",
    "audit_pilot_data.py",
    "audit_judge_metrics.py",
    "analyze_committee.py",
    "committee_demo.py",
)


def run_all(work: Path = ROOT) -> None:
    for script in ANALYSES:
        print(f"Rebuilding with {script}", flush=True)
        subprocess.run(
            [sys.executable, "-B", "-E", "-s", "-X", "utf8", f"scripts/{script}"],
            cwd=work,
            check=True,
            stdout=subprocess.DEVNULL,
        )


if __name__ == "__main__":
    run_all()
    print("All 13 judges: results/ultra_panel/judges.csv")
    print("Both series and the shared-seed subset: results/reliability/")
