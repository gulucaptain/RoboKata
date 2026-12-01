"""Build the released dual-query/top-demo plan from portable user manifests."""

import argparse
import hashlib
import json
from pathlib import Path
import re

from prepare import DUAL_ENCODING, SCHEMA, read_json, sha256, write_json


def build_plan(manifest_path, work):
    manifest_path = Path(manifest_path).resolve()
    source = read_json(manifest_path)
    if source.get("schema") != "robokata_manifest_v1":
        raise ValueError("Expected schema robokata_manifest_v1")
    if source.get("action_representation") != "roboicl_world_hand10_absolute":
        raise ValueError("This recipe requires roboicl_world_hand10_absolute")
    records = {}
    for row in source["records"]:
        episode = row["id"]
        if not isinstance(episode, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", episode) or episode in records:
            raise ValueError(f"Unsafe or duplicate recording ID: {episode}")
        if row.get("kind") not in ("franka", "aloha"):
            raise ValueError(f"Expected franka or aloha recording kind: {episode}")
        if not isinstance(row["frames"], int) or isinstance(row["frames"], bool) or row["frames"] < 2:
            raise ValueError(f"Expected at least two frames: {episode}")
        if not all(isinstance(row.get(k), str) and row[k] for k in ("family", "task_id")):
            raise ValueError(f"Expected nonempty family and task_id: {episode}")
        if "lineage_family" in row and (not isinstance(row["lineage_family"], str) or not row["lineage_family"]):
            raise ValueError(f"Invalid lineage_family: {episode}")
        path = (manifest_path.parent / row["path"]).resolve()
        if (row["kind"] == "franka" and path.suffix != ".npz") or (row["kind"] == "aloha" and path.suffix != ".hdf5"):
            raise ValueError(f"Container does not match recording kind: {episode}")
        digest = sha256(path)
        if row.get("sha256", digest) != digest:
            raise ValueError(f"Source hash mismatch: {episode}")
        records[episode] = {k: row[k] for k in ("family", "task_id", "frames", "kind")}
        records[episode].update(
            lineage_family=row.get("lineage_family", row["family"]),
            recording_path=str(path), source_sha256=digest, source_dataset="custom",
        )
    pairs = {}
    split_families, split_hashes = {}, {}
    for split in ("train", "validation"):
        pairs[split] = []
        families, hashes, seen = set(), set(), set()
        for pair in source["pairs"][split]:
            query, demo = pair["query"], pair["demo"]
            if query == demo or (query, demo) in seen:
                raise ValueError("Self-pairs and duplicate pairs are not permitted")
            q, d = records[query], records[demo]
            if q["kind"] != "franka" or q["task_id"] != d["task_id"]:
                raise ValueError("Pairs require a Franka query and matching task IDs")
            q_family = {q["family"], q["lineage_family"]}
            d_family = {d["family"], d["lineage_family"]}
            if q_family & d_family or q["source_sha256"] == d["source_sha256"]:
                raise ValueError("Demo and query must have independent physical families and source files")
            seen.add((query, demo))
            families.update(q_family | d_family)
            hashes.update((q["source_sha256"], d["source_sha256"]))
            pairs[split].append(dict(query=query, demo=demo, task_id=q["task_id"], self_pair=False,
                                    demo_embodiment="franka-panda" if d["kind"] == "franka" else "aloha-agilex"))
        if not pairs[split]:
            raise ValueError(f"Empty {split} split")
        split_families[split], split_hashes[split] = families, hashes
    if split_families["train"] & split_families["validation"] or split_hashes["train"] & split_hashes["validation"]:
        raise ValueError("Training and validation share a physical family or recording content")
    used = {p[r] for rows in pairs.values() for p in rows for r in ("query", "demo")}
    records = {k: records[k] for k in sorted(used)}
    identity = dict(manifest_sha256=sha256(manifest_path),
                    recordings={k: v["source_sha256"] for k, v in records.items()})
    plan = dict(schema=SCHEMA, encoding=DUAL_ENCODING, demo_top_view=True,
                dataset="robokata_custom_v1", source_root=str(manifest_path.parent),
                bundle_sha256=hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
                source_manifests=identity, split_seed=source.get("seed", 1),
                records=records, pairs=pairs, validation_families=sorted(split_families["validation"]),
                evaluation_protocol="user_supplied_independent_family_holdout")
    destination = Path(work).resolve() / "plan.json"
    if destination.exists() and read_json(destination) != plan:
        raise ValueError("Work directory already contains a different plan")
    write_json(destination, plan)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    plan = build_plan(args.manifest, args.work)
    print(json.dumps(dict(records=len(plan["records"]),
                          pairs={k: len(v) for k, v in plan["pairs"].items()}), indent=2))


if __name__ == "__main__":
    main()
