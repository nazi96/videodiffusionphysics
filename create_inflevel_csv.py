#!/usr/bin/env python3
"""
Build the InfLevel CSVs: one with every video and one per principle, with the
plausibility label derived from the event code in each file name.
"""

# What does this file do?
# It builds a table of InfLevel videos for three physical principles.
# Each MP4 file name contains a short code that describes the event.
# The script reads that code to assign a label without playing the video.
# A label of 1 means physically plausible. A label of 0 means impossible.
#
# Follow one example from disk to CSV
# 1. _iter_videos finds an MP4 file in a principle folder.
# 2. _parse_filename splits its name into fields such as view and event_code.
# 3. _label_for uses the principle and the code together to choose 0 or 1.
# 4. main writes a combined CSV and a smaller CSV for each principle it found.
#
# Later, InfLevelDataset uses videoid to locate the MP4 and label to read
# the correct answer. This script only prepares the tables.
#
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path
from typing import Iterator, Optional


# These are the three folder names the script looks for under data_dir.
PRINCIPLES = ("continuity", "gravity", "solidity")


def _parse_filename(name: str) -> Optional[dict]:
    """Parse an InfLevel file name into its parts: six for continuity (the last two are the event
    code and the direction), five for gravity and solidity. Returns ``None`` if it does not fit."""
    # Example file name for continuity
    # cam1__continuity__box__ball__vi__left.mp4
    # Remove .mp4, then split at each double underscore. This gives six pieces.
    # A single underscore inside an object name would stay part of that name.
    stem = Path(name).stem
    parts = stem.split("__")

    # The six pieces describe the view, principle, two objects, event code,
    # and direction. In this example, code is "vi" and direction is "left".
    if len(parts) == 6:
        view, principle, obj_a, obj_b, code, direction = parts
        # Only two letters are allowed here, v and i. The code must be two letters long.
        # For example, "vi" passes this check and "vx" fails it.
        if len(code) != 2 or set(code) - {"v", "i"}:
            return None
        return {
            "view":        view,
            "principle":   principle,
            "object_a":    obj_a,
            "object_b":    obj_b,
            "event_code":  code,
            # This name has a direction but no cover field. Keep the cover column empty.
            "cover_state": "",
            "direction":   direction,
        }

    # Example file name for gravity
    # cam1__gravity__box__ball__cv.mp4
    # Gravity and solidity names have five pieces. The last one is the code.
    if len(parts) == 5:
        view, principle, obj_a, obj_b, code = parts
        # The first letter must be c (covered) or u (uncovered).
        # The second letter must be v or i. We need both letters to get the label.
        if len(code) != 2 or code[0] not in ("c", "u") or code[1] not in ("v", "i"):
            return None
        return {
            "view":        view,
            "principle":   principle,
            "object_a":    obj_a,
            "object_b":    obj_b,
            "event_code":  code,
            # For "cv", the first letter gives "covered". This name has no direction.
            "cover_state": "covered" if code[0] == "c" else "uncovered",
            "direction":   "",
        }

    # A name with a different number of pieces reaches this line. main skips it.
    return None


def _label_for(principle: str, code: str) -> int:
    """Label from the event code: continuity ``vv``/``ii`` and gravity/solidity ``cv``/``ui`` are
    plausible (1); the other codes are impossible (0)."""
    # For continuity, matching letters give 1 and different letters give 0.
    # All four cases are vv = 1, ii = 1, vi = 0, and iv = 0.
    # Our example ends in vi__left, so its label is 0. Direction stays in the CSV.
    if principle == "continuity":
        return 1 if code in ("vv", "ii") else 0
    # For gravity and solidity, the four cases are cv = 1, ui = 1, ci = 0, uv = 0.
    # For example, cv and uv both end in v but have different labels.
    # The cover state changes which outcome counts as plausible.
    return 1 if code in ("cv", "ui") else 0


def _iter_videos(data_dir: Path) -> Iterator[Path]:
    """Yield .mp4 files under continuity/gravity/solidity, skipping macOS junk."""
    # Look directly inside each principle folder. Skip a folder if it is absent.
    for principle in PRINCIPLES:
        pdir = data_dir / principle
        if not pdir.is_dir():
            continue
        for p in sorted(pdir.iterdir()):
            # Ignore non-MP4 entries and the extra files that macOS creates with a ._ prefix.
            if p.suffix != ".mp4" or p.name.startswith("._"):
                continue
            yield p


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create an InfLevel CSV of videos with derived labels.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    # Pass the folder that contains the principle folders. The -o option sets
    # the name of the combined CSV and the base name of the smaller CSVs.
    parser.add_argument(
        "data_dir", type=Path,
        help="Root inflevel_{lab,sim} dir (contains continuity/ gravity/ solidity/)",
    )
    parser.add_argument(
        "--output", "-o", type=Path, default=Path("inflevel.csv"),
        help="Output CSV path (default: inflevel.csv)",
    )
    args = parser.parse_args()

    data_dir = args.data_dir.expanduser().resolve()
    if not data_dir.is_dir():
        print(f"Error: data directory not found: {data_dir}", file=sys.stderr)
        sys.exit(1)

    # Both the combined and smaller CSVs use these columns in this exact order.
    FIELDS = [
        "videoid", "label", "principle", "view",
        "object_a", "object_b", "event_code", "cover_state", "direction",
    ]

    rows: list[dict] = []
    code_counts: Counter = Counter()
    skipped = 0

    for p in _iter_videos(data_dir):
        # Parse only the file name. Keep the full path p for the videoid column.
        meta = _parse_filename(p.name)
        if meta is None:
            # If the name cannot be parsed, report it and move on without assigning a label.
            skipped += 1
            print(f"  WARNING  unparseable filename: {p.name}", file=sys.stderr)
            continue

        # Use the principle written in the file name for both labeling and grouping.
        # The counter tracks how often each pair of principle and code appears.
        principle = meta["principle"]
        code = meta["event_code"]
        code_counts[(principle, code)] += 1

        # videoid keeps the path relative to data_dir. The label comes from _label_for.
        # **meta adds the other seven fields from the file name to the same row.
        #
        # Here are the two example rows in FIELDS order. Two commas in a row mean
        # an empty cover_state. A final comma means an empty direction.
        # continuity/cam1__continuity__box__ball__vi__left.mp4,0,continuity,cam1,box,ball,vi,,left
        # gravity/cam1__gravity__box__ball__cv.mp4,1,gravity,cam1,box,ball,cv,covered,
        rows.append({
            "videoid": str(p.relative_to(data_dir)),
            "label":   _label_for(principle, code),
            **meta,
        })

    # Stop before writing any files if no names passed the checks.
    if not rows:
        print("Error: no valid videos found.", file=sys.stderr)
        sys.exit(1)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    def _write_csv(path: Path, rs: list[dict]) -> None:
        # Write the header once, then one line per video in rs. Opening with "w"
        # replaces an existing CSV at this path. The MP4 files stay unchanged.
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rs)

    # Combined CSV (all principles)
    # With just our two examples, inflevel.csv contains both rows.
    _write_csv(args.output, rows)

    # One CSV per principle, named <stem>_<principle>.<suffix>
    stem, suffix = args.output.stem, args.output.suffix
    parent = args.output.parent
    # Each smaller CSV gets the same header and only the rows for its principle.
    # Our two examples create inflevel_continuity.csv and inflevel_gravity.csv.
    # There is no solidity CSV unless a solidity row was found.
    for principle in sorted({r["principle"] for r in rows}):
        sub = [r for r in rows if r["principle"] == principle]
        sub_path = parent / f"{stem}_{principle}{suffix}"
        _write_csv(sub_path, sub)
        n1 = sum(r["label"] == 1 for r in sub)
        n0 = sum(r["label"] == 0 for r in sub)
        print(f"Wrote {len(sub)} rows to {sub_path}  (plausible={n1}, impossible={n0})")

    # ── summary ──────────────────────────────────────────────────────────────
    # Count labels across the combined table once. The two examples give one
    # plausible video and one impossible video, even though each row is saved twice.
    n_pos = sum(r["label"] == 1 for r in rows)
    n_neg = sum(r["label"] == 0 for r in rows)
    principles_seen = sorted({r["principle"] for r in rows})

    print(f"Wrote {len(rows)} rows to {args.output}")
    print(f"  Plausible   : {n_pos}")
    print(f"  Impossible  : {n_neg}")
    print(f"  Principles  : {', '.join(principles_seen)}")
    print(f"  Event codes (principle, code → count):")
    for (pr, code), n in sorted(code_counts.items()):
        print(f"      {pr:11s} {code:2s}  {n}")
    if skipped:
        print(f"  Skipped (unparseable): {skipped}")


if __name__ == "__main__":
    main()
