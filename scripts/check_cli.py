"""Check that public command-line entry points import without weights or CUDA."""

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ENTRIES = ["roboicl/prepare.py", "roboicl/check_data.py", "roboicl/plan_manifest.py",
           "roboicl/demo_features.py", "roboicl/semantic_features.py", "roboicl/train_entry.py",
           "roboicl/launch.py", "roboicl/infer_checkpoint.py", "roboicl/infer_pair.py",
           "roboicl/export_checkpoint.py", "scripts/download_assets.py"]


def main():
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = str(ROOT / "backend") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    for entry in ENTRIES:
        result = subprocess.run([sys.executable, str(ROOT / entry), "--help"],
                                env=env, capture_output=True, text=True, timeout=90)
        if result.returncode:
            print(result.stderr, file=sys.stderr)
            raise SystemExit(f"CLI import failed: {entry}")
        print(f"OK: {entry}")


if __name__ == "__main__":
    main()
