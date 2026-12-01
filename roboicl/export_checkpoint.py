"""Export one completed indexed training epoch locally, without uploading."""

import argparse
from pathlib import Path
import shutil
import tempfile

from prepare import read_json, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New local export directory")
    args = parser.parse_args()
    from publish_epochs import adapter_contract, export_epoch

    if args.output.exists():
        parser.error("--output must be a new directory")
    settings = read_json(args.run / "config.json")
    if not settings.get("ig_foresight_indexing"):
        parser.error("Export requires the full RoboKata model (DCA + SF + FI)")
    normalization_digest = sha256(args.normalization)
    if read_json(args.normalization) != settings.get("ig_normalization"):
        # Native settings store the normalized bounds as part of the full config.
        original = Path(settings["ig_app_config"]["normalization_path"])
        if normalization_digest != sha256(original):
            parser.error("--normalization differs from the training statistics")
    updates = read_json(args.run / "sampling_contract.json")["updates_per_epoch"]
    if not 1 <= args.epoch <= settings["ig_total_epochs"]:
        parser.error("--epoch is outside the training schedule")
    config = adapter_contract(settings)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent, prefix=".robokata-export-") as temporary:
        staged = Path(temporary) / "bundle"
        staged.mkdir()
        receipt = export_epoch(args.checkpoint, staged / "adapter.safetensors", args.epoch, updates, config)
        config["normalization_sha256"] = normalization_digest
        write_json(staged / "adapter_config.json", config)
        write_json(staged / "adapter.json", receipt)
        shutil.copyfile(args.normalization, staged / "normalization.json")
        staged.rename(args.output)
    print(f"Exported epoch {args.epoch} to {args.output}")


if __name__ == "__main__":
    main()
