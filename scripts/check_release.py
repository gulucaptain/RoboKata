"""Audit source syntax, local documentation links and public-release contents."""

import ast
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
IGNORED = {".git", ".venv", "__pycache__", ".pytest_cache"}


def main():
    errors = []
    files = [p for p in ROOT.rglob("*") if p.is_file() and not IGNORED.intersection(p.relative_to(ROOT).parts)]
    forbidden = {".pt", ".pth", ".safetensors", ".npz", ".hdf5", ".h5", ".zip"}
    sensitive = [re.compile(r"(?:hf_|gh[pousr]_)[A-Za-z0-9]{24,}"),
                 re.compile(r"(?m)^-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----"),
                 re.compile(r"/(?:data|home)/[A-Za-z0-9_-]+/"),
                 re.compile(r"/Users/[A-Za-z0-9_-]+/")]
    for path in files:
        relative = path.relative_to(ROOT)
        if path.is_symlink() or path.suffix in forbidden or path.stat().st_size > 2 * 1024**2:
            errors.append(f"Unexpected asset, symlink or large file: {relative}")
            continue
        if relative == Path("docs/assets/robokata-overview.png"):
            with path.open("rb") as figure:
                if figure.read(8) != b"\x89PNG\r\n\x1a\n":
                    errors.append(f"Invalid overview figure: {relative}")
            continue
        try:
            content = path.read_text()
        except UnicodeDecodeError:
            errors.append(f"Unexpected binary file: {relative}")
            continue
        if any(pattern.search(content) for pattern in sensitive):
            errors.append(f"Private path or credential-like content: {relative}")
        try:
            if path.suffix == ".py":
                ast.parse(content, filename=str(relative))
            elif path.suffix == ".json":
                json.loads(content)
        except (SyntaxError, ValueError) as error:
            errors.append(f"Invalid syntax: {relative}: {error}")
        if path.suffix == ".md":
            for target in re.findall(r"\]\(([^)\s]+)\)", content):
                if "://" in target or target.startswith(("#", "mailto:")):
                    continue
                local = unquote(target.split("#", 1)[0])
                if local and not (path.parent / local).exists():
                    errors.append(f"Broken documentation link: {relative}: {target}")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        raise SystemExit(1)
    print(f"Passed source/publication audit: {len(files)} files")


if __name__ == "__main__":
    main()
