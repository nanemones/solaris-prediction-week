"""Deterministic sandbox entrypoint for make.fun predicted-predictions-week-01.

Copies the bound PREDICTED.json receipt from the repository/container root
into the sandbox output directory (/output/PREDICTED.json by default, or
$MAKEFUN_OUTPUT_DIR/PREDICTED.json when overridden for local testing).
"""

from __future__ import annotations

import os
from pathlib import Path
import sys


def resolve_source_path(repo_dir: Path | None = None) -> Path:
    """Locate PREDICTED.json preferring /bot/PREDICTED.json in sandbox containers."""
    candidates = [Path("/bot/PREDICTED.json")]
    base = repo_dir if repo_dir is not None else Path(__file__).resolve().parent
    candidates.append(base / "PREDICTED.json")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "PREDICTED.json not found in /bot/PREDICTED.json or repository root"
    )


def resolve_output_dir(output_dir: str | Path | None = None) -> Path:
    """Resolve the target output directory deterministically."""
    if output_dir is not None:
        return Path(output_dir)
    env_dir = os.environ.get("MAKEFUN_OUTPUT_DIR")
    if env_dir:
        return Path(env_dir)
    return Path("/output")


def copy_predicted_bind(
    repo_dir: Path | None = None,
    output_dir: str | Path | None = None,
) -> Path:
    """Copy PREDICTED.json byte-for-byte into the output directory."""
    src = resolve_source_path(repo_dir=repo_dir)
    out_dir = resolve_output_dir(output_dir=output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / "PREDICTED.json"
    payload = src.read_bytes()
    dst.write_bytes(payload)
    return dst


def main() -> int:
    copy_predicted_bind()
    return 0


if __name__ == "__main__":
    sys.exit(main())
