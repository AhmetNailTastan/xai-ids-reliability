"""Record the paper results after a deliberate source update.

Do not run this to silence a verification failure. Check the changed source and
the corresponding manuscript values first, then publish a new version.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "results"
INCLUDED_DIRS = (
    "figure_sources", "figures", "oos_sensitivity", "rq3_oos_inference",
    "rq4_mask_sensitivity",
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    files = sorted(
        path for name in INCLUDED_DIRS for path in (ROOT / name).iterdir()
        if path.is_file()
    )
    expected_count = 18
    if len(files) != expected_count:
        raise ValueError(f"Expected {expected_count} paper assets, found {len(files)}")
    manifest = {
        "schema_version": 1,
        "scope": "Paper figures, out-of-sample checks, RQ3 held-out inference, and RQ4 mask sensitivity",
        "files": [
            {
                "path": path.relative_to(ROOT).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": digest(path),
            }
            for path in files
        ],
    }
    target = ROOT / "asset_manifest.json"
    target.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"Recorded {len(files)} assets in {target}")
    print(f"Manifest SHA-256: {digest(target)}")


if __name__ == "__main__":
    main()
