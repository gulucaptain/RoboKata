"""Download versioned public model assets; never downloads training recordings."""

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

BASE_REPO = "Robbyant-Research/zero-wam-pretrain"
BASE_REVISION = "7040c4195df216c900334ef62d5fdcf05c0601aa"
UPSTREAM_REVISION = "08e2c4ae41e2b63573a299825cebe6753481407c"
ADAPTER_REPO = "gulucaptain/RoboKata"
ADAPTER_FILES = ["adapter.safetensors", "adapter_config.json", "normalization.json", "adapter.json"]
EMPTY_TEXT_GIT_BLOB = "5b530130b55229be5484bddaf32d3d7194473451"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Asset directory outside the source checkout")
    parser.add_argument("--component", choices=("base", "dino", "empty-text", "adapter", "all"), default="all")
    parser.add_argument("--dino-revision", default="main", help="Resolved to a commit and recorded in assets.json")
    args = parser.parse_args()
    from huggingface_hub import HfApi, snapshot_download

    output = args.output.expanduser().resolve()
    root = Path(__file__).resolve().parents[1]
    if output.is_relative_to(root):
        parser.error("Store downloaded model files outside the source checkout")
    output.mkdir(parents=True, exist_ok=True)
    receipt_path = output / "assets.json"
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
    selected = {"base", "dino", "empty-text", "adapter"} if args.component == "all" else {args.component}
    for kind in ("base", "dino", "adapter"):
        if kind not in selected:
            continue
        if kind == "base":
            repo, revision = BASE_REPO, BASE_REVISION
            patterns = ["transformer/*", "vae/*"]
        elif kind == "dino":
            repo = "facebook/dinov2-base"
            revision = HfApi().model_info(repo, revision=args.dino_revision).sha
            patterns = ["config.json", "model.safetensors"]
        else:
            repo = ADAPTER_REPO
            info = HfApi().model_info(repo, revision="main")
            revision = info.sha
            patterns = ADAPTER_FILES
            missing = set(patterns) - {file.rfilename for file in info.siblings}
            if missing:
                raise RuntimeError(f"Official RoboKata release is missing files: {sorted(missing)}")
        snapshot_download(repo, revision=revision, local_dir=output / kind, allow_patterns=patterns)
        receipt[kind] = dict(repo=repo, revision=revision, directory=kind)
    if "empty-text" in selected:
        url = f"https://raw.githubusercontent.com/robbyant-research/Zero-WAM/{UPSTREAM_REVISION}/wan_va/assets/empty_text_emb.pt"
        data = urllib.request.urlopen(url, timeout=60).read()
        git_blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if git_blob != EMPTY_TEXT_GIT_BLOB:
            raise ValueError("Upstream empty text asset differs from its pinned Git blob")
        destination = output / "empty_text_emb.pt"
        if destination.exists() and destination.read_bytes() != data:
            raise ValueError("Existing empty text asset differs; use a new asset directory")
        destination.write_bytes(data)
        receipt["empty_text"] = dict(upstream_revision=UPSTREAM_REVISION, git_blob=git_blob,
                                     sha256=hashlib.sha256(data).hexdigest())
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Asset provenance: {receipt_path}")


if __name__ == "__main__":
    main()
