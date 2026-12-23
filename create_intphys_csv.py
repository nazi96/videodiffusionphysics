#!/usr/bin/env python3
"""
Build the IntPhys CSV: one row per scene, with the plausibility label read
from the scene's ``status.json``.
"""

# What does this file do?
# It makes a table of IntPhys videos and their correct labels. Each video is a
# folder of PNG frames. The dataset already tells us whether the event is possible.
# This script reads that answer from status.json without looking at the pixels.
#
# Follow one example from disk to CSV
# 1. _iter_scenes finds a folder such as O1/01/2 under the dev directory.
# 2. _build_row reads the answer, counts the frames, and builds one row.
# 3. main writes the rows to intphys_dev.csv by default.
#
# Later, IntPhysDataset in data_pipeline/data_modules.py uses videoid to find
# the frames and label to keep the correct answer with the video.
#
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Iterator


# ============================================================================
# Scene discovery
# ============================================================================


def _iter_scenes(data_dir: Path) -> Iterator[Path]:
    """Yield the scene folders (``O1/01/1`` ...) in sorted order, so the CSV order is stable."""
    # Start at the dev folder. The first level has names such as O1, O2, and O3.
    # Sorting each level gives the same row order each time we scan the same folders.
    for split_dir in sorted(data_dir.iterdir()):
        if not split_dir.is_dir() or not split_dir.name.startswith("O"):
            continue

        # In O1/01/2, the middle folder "01" identifies the scenario within O1.
        for scenario_dir in sorted(split_dir.iterdir(), key=lambda p: p.name):
            if not scenario_dir.is_dir():
                continue

            # The last folder selects a version of that scenario. The folder number
            # alone cannot tell us whether the event is physically possible.
            for condition_dir in sorted(scenario_dir.iterdir(), key=lambda p: p.name):
                if not condition_dir.is_dir():
                    continue

                scene_dir = condition_dir / "scene"
                status_file = condition_dir / "status.json"

                # We need both the frame folder and the metadata file. If either is missing,
                # this loop skips the folder before main tries to build a row.
                if scene_dir.is_dir() and status_file.is_file():
                    # Pass O1/01/2 to main. This folder is called leaf in _build_row.
                    yield condition_dir


# ============================================================================
# Row builder
# ============================================================================


def _build_row(leaf: Path, data_dir: Path) -> dict:
    """Read metadata for one scene and return a CSV row dict."""
    # For a video at /data/dev/O1/01/2, read /data/dev/O1/01/2/status.json.
    # json.load turns the file contents into a Python dictionary.
    with open(leaf / "status.json") as f:
        status = json.load(f)

    # Example JSON for an impossible event
    # {"header": {"is_possible": false}}
    # The first key, "header", gives us the inner dictionary. The second key,
    # "is_possible", gives us the Python value False. We store it as label 0.
    # If the JSON value is true, Python reads True and the label is 1.
    is_possible: bool = status["header"]["is_possible"]
    label = 1 if is_possible else 0

    # Count the .png files in this scene folder. Three files give num_frames = 3.
    # This counts the original frames before the data loader changes the clip length.
    png_count = len(list((leaf / "scene").glob("*.png")))

    # Derive structural fields from path components
    # Expected relative path:  O1/01/1
    # Remove the dataset root so the CSV can also work on another machine.
    # For example, /data/dev/O1/01/2 becomes O1/01/2 when data_dir is /data/dev.
    rel = leaf.relative_to(data_dir)
    parts = rel.parts  # ('O1', '01', '1')

    # With three frames and is_possible set to false, this example becomes
    # videoid,label,split,scenario,condition,num_frames
    # O1/01/2,0,O1,01,2,3
    # Here 2 identifies the version of the scene. The label 0 came from status.json.
    return {
        "videoid":    str(rel),
        "label":      label,
        "split":      parts[0] if len(parts) > 0 else "",
        "scenario":   parts[1] if len(parts) > 1 else "",
        "condition":  parts[2] if len(parts) > 2 else "",
        "num_frames": png_count,
    }


# ============================================================================
# Main
# ============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create an IntPhys CSV from a dev directory.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    # Pass the parent folder of O1, O2, and O3. Use -o to choose a different CSV path.
    parser.add_argument(
        "data_dir",
        type=Path,
        help="Root dev directory (contains O1/, O2/, O3/)",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=Path("intphys_dev.csv"),
        help="Output CSV path (default: intphys_dev.csv)",
    )
    args = parser.parse_args()

    data_dir: Path = args.data_dir.expanduser().resolve()
    if not data_dir.is_dir():
        print(f"Error: data directory not found: {data_dir}", file=sys.stderr)
        sys.exit(1)

    # This list sets the column order. Each name matches a key returned by _build_row.
    FIELDS = ["videoid", "label", "split", "scenario", "condition", "num_frames"]

    rows = []
    errors = []

    # Each successful call adds one row. If a file has invalid JSON or a missing
    # key, record the error and keep processing the remaining scenes.
    for leaf in _iter_scenes(data_dir):
        try:
            rows.append(_build_row(leaf, data_dir))
        except Exception as exc:
            errors.append((leaf, exc))
            print(f"  WARNING  {leaf}: {exc}", file=sys.stderr)

    # If no rows were built, stop before opening the output file.
    if not rows:
        print("Error: no valid scenes found.", file=sys.stderr)
        sys.exit(1)

    # Create the output folder if needed. Opening the CSV with "w" replaces
    # its previous contents. The original images and JSON files stay unchanged.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        # Write the column names once, then write the values for each scene.
        writer.writeheader()
        writer.writerows(rows)

    # ── summary ───────────────────────────────────────────────────────────────
    # These counts cover only rows written to the CSV. For example, labels
    # [1, 0, 1] give two possible events and one impossible event.
    n_possible = sum(1 for r in rows if r["label"] == 1)
    n_impossible = sum(1 for r in rows if r["label"] == 0)

    # The sets keep each value once. Frame counts [3, 3, 5] appear as [3, 5].
    splits = sorted({r["split"] for r in rows})
    frame_counts = sorted({r["num_frames"] for r in rows})

    print(f"Wrote {len(rows)} scenes to {args.output}")
    print(f"  Plausible     : {n_possible}")
    print(f"  Not plausible : {n_impossible}")
    print(f"  Splits        : {', '.join(splits)}")
    print(f"  Frame counts  : {frame_counts}")
    if errors:
        print(f"  Skipped (errors): {len(errors)}")


if __name__ == "__main__":
    main()
