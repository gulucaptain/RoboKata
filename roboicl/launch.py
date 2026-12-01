"""Launch the full recipe from a portable JSON configuration."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def command(args):
    config = json.loads(args.config.read_text())
    gpus = args.gpu_ids.split(",")
    if len(gpus) != config["world_size"] or len(set(gpus)) != len(gpus) or any(not g.isdigit() for g in gpus):
        raise ValueError("--gpu-ids must list one distinct allocated GPU per configured rank")
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
           f"--nproc-per-node={config['world_size']}", str(ROOT / "roboicl/train_entry.py")]
    for name in ("work", "model", "empty_text", "run_dir"):
        cmd.extend(("--" + name.replace("_", "-"), str(getattr(args, name).expanduser().resolve())))
    for name in ("demo_features", "semantic_features"):
        path = getattr(args, name) or args.work / ("demo-dino.pt" if name == "demo_features" else "query-dino.pt")
        flag = "--dca-features" if name == "demo_features" else "--sf-features"
        cmd.extend((flag, str(path.expanduser().resolve())))
    for name in ("batch_per_gpu", "epochs", "learning_rate", "warmup_steps", "demo_dropout", "semantic_weight",
                 "key_weight", "seed", "num_workers"):
        cmd.extend(("--" + name.replace("_", "-"), str(config[name])))
    cmd.extend(("--foresight-indexing", "--save-epoch-freq", "1"))
    if args.resume_from:
        cmd.extend(("--resume-from", str(args.resume_from.expanduser().resolve())))
    if args.dry_run:
        cmd.append("--dry-run")
    return cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/train.json")
    parser.add_argument("--gpu-ids", required=True, help="Comma-separated GPU IDs already allocated to this job")
    for name in ("work", "model", "empty-text", "run-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--dca-features", "--demo-features", dest="demo_features", type=Path)
    parser.add_argument("--sf-features", "--semantic-features", dest="semantic_features", type=Path)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--print-command", action="store_true", help="Print argv only, without starting any process")
    parser.add_argument("--dry-run", action="store_true", help="Run the trainer's verified CPU configuration check")
    args = parser.parse_args()
    cmd = command(args)
    if args.print_command:
        print(json.dumps(cmd, indent=2))
        return
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu_ids)
    env["PYTHONPATH"] = str(ROOT / "backend") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main()
