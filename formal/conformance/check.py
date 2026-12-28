#!/usr/bin/env python3
"""Compare Lean dumps with the real coffee-ten interpreter, lowerer, and C emitter."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FORMAL = ROOT / "formal"
CASES = FORMAL / "conformance" / "cases.txt"


def run(cmd: list[str], cwd: Path) -> str:
    proc = subprocess.run(cmd, cwd=cwd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        raise SystemExit(f"command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc.stdout


def parse_blocks(text: str) -> dict[str, dict[str, list[str]]]:
    blocks: dict[str, dict[str, list[str]]] = {}
    cur = None
    for line in text.splitlines():
        if not line.strip():
            continue
        key, _, rest = line.partition(" ")
        if key == "CASE":
            cur = rest
            blocks[cur] = {}
            continue
        if cur is None:
            raise SystemExit(f"line outside case: {line}")
        blocks[cur].setdefault(key, []).append(rest)
    return blocks


def one(block: dict[str, list[str]], key: str) -> str:
    vals = block.get(key)
    if not vals or len(vals) != 1:
        raise SystemExit(f"expected one {key}, got {vals}")
    return vals[0]


def main() -> None:
    lean = run(
        ["lake", "env", "coffee_eval", str(CASES)],
        FORMAL,
    )
    rust = run(
        [
            "cargo",
            "run",
            "--quiet",
            "--manifest-path",
            str(FORMAL / "conformance" / "Cargo.toml"),
            "--",
            str(CASES),
        ],
        ROOT,
    )
    lean_blocks = parse_blocks(lean)
    rust_blocks = parse_blocks(rust)
    if lean_blocks.keys() != rust_blocks.keys():
        raise SystemExit(
            f"case mismatch: lean={sorted(lean_blocks)} rust={sorted(rust_blocks)}"
        )
    for name, lb in lean_blocks.items():
        rb = rust_blocks[name]
        if one(lb, "CSE") != "ok":
            raise SystemExit(f"{name}: Lean CSE failed: {one(lb, 'CSE')}")
        if one(lb, "VALUE") != one(rb, "VALUE"):
            raise SystemExit(
                f"{name}: value mismatch lean={one(lb, 'VALUE')} rust={one(rb, 'VALUE')}"
            )
        if one(lb, "CSE_VALUE") != one(lb, "VALUE"):
            raise SystemExit(f"{name}: Lean CSE value drifted from graph value")
        if one(lb, "PIPE_VALUE") != one(lb, "VALUE"):
            raise SystemExit(f"{name}: Lean pipeline value drifted from graph value")
        if lb.get("NEST") != rb.get("NEST"):
            raise SystemExit(
                f"{name}: lowered nests differ\n lean={lb.get('NEST')}\n rust={rb.get('NEST')}"
            )
        if one(lb, "HOIST") != one(rb, "CTEMPS"):
            raise SystemExit(
                f"{name}: hoist temp count lean={one(lb, 'HOIST')} rust C temps={one(rb, 'CTEMPS')}"
            )
        print(f"ok {name}")
    print(f"{len(lean_blocks)} cases matched")


if __name__ == "__main__":
    main()
