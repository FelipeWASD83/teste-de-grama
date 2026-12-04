"""Starts the game without a console window (what play.bat runs). Errors go to data/log.txt."""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "data" / "log.txt"


def main():
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "w", encoding="utf-8") as log:
        log.write(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        log.flush()
        subprocess.call([sys.executable, "-m", "game.main"], cwd=ROOT, stdout=log, stderr=log,
                        creationflags=0x08000000)   # CREATE_NO_WINDOW


if __name__ == "__main__":
    main()
