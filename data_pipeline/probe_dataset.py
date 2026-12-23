"""
Datasets that load the saved block features for the probes, and the helpers
that index a run folder into a CSV.
"""

# What does this file do?
# After inference.py saves Wan's features, this file pairs each video with
# the answer we want a probe to predict. We can reuse the saved features
# without running Wan again. The probe scripts handle training.
#
# How to follow one video through this file
# 1. Pick an inversion step, for example 50. This is a noise step for the whole clip.
# 2. A CSV builder finds the feature folder and reads the answer from meta.json.
# 3. When we ask for dataset[i], PyTorch calls __getitem__(i). It loads the
#    features for row i from block_outputs.pt and returns one vector per block.
#
# Which path should I read?
# - For IntPhys, follow build_probe_csv and ProbeDataset. The answer is a label.
# - For the PhyWorld ball experiment, follow build_regress_csv and RegressDataset.
#   The answers are the starting horizontal position x0 and the starting speed v0.
#
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


# Debug: replace loaded features with deterministic random noise of the same shape.
# Trivial-classifiability sanity check — remove before release.
# With this switch off, both datasets use the saved features. Turning it on
# lets us check how well a probe can do with random numbers of the same shape.
_DEBUG_RANDOM_FEATURES = False


class ProbeDataset(Dataset):
    """Saved block features of one scene per item, with its plausibility label.

    Each item is ``block_outputs.pt`` averaged over tokens: ``(num_blocks, D)``.

    Args:
        csv_path:      CSV with one row per scene.
        scene_dir_col: Column with the folder that holds ``block_outputs.pt``.
        label_col:     Column with the label (1 = plausible).
    """

    def __init__(
        self,
        csv_path: str | Path,
        scene_dir_col: str = "scene_dir",
        label_col: str = "label",
    ):
        # Read the small table first. Each row points to one folder and gives one label.
        # We wait until __getitem__ to load the larger feature tensors.
        df = pd.read_csv(csv_path)
        self.scene_dirs = df[scene_dir_col].tolist()
        self.labels = df[label_col].tolist()

    # Count the scenes listed in the CSV. Each scene can contain many blocks.
    def __len__(self) -> int:
        return len(self.scene_dirs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        # For example, dataset[2] uses the third row for both the feature path and the label.
        # Here idx selects a video. It does not select a transformer block or a frame.
        scene_dir = Path(self.scene_dirs[idx])
        # If scene_dir is run/clip_A/step_0050, this reads
        # run/clip_A/step_0050/block_outputs.pt. The file holds all saved blocks for clip_A.
        # The three axes are block, token, and feature value. There is no batch axis yet.
        # For example, feat[0, 1, 0] is the first value of the second token in the first saved block.
        feat = torch.load(scene_dir / "block_outputs.pt", weights_only=True)  # (num_blocks, seq, D)
        # if feat.dim() == 3 and feat.shape[1] != 1000:
        #     seq_idx = torch.linspace(0, feat.shape[1] - 1, 1000).long()
        #     feat = feat[:, seq_idx, :]  # (num_blocks, 1000, D)
        # The three commented lines above are inactive. All saved tokens reach the mean below.
        # In debug mode, using idx as the seed gives the same random features for the same row.
        if _DEBUG_RANDOM_FEATURES:
            g = torch.Generator().manual_seed(idx)
            feat = torch.randn(feat.shape, generator=g, dtype=feat.dtype)
        # For IntPhys, 1 means physically possible and 0 means physically impossible.
        label = int(self.labels[idx])
        # Mean pooling example with 2 blocks, 3 tokens per block, and 2 values per token.
        # Imagine the file still holds all three tokens. Its shape is (2, 3, 2).
        # Block 0 has [1, 2], [3, 4], [5, 6]. Block 1 has [2, 6], [4, 9], [6, 12].
        # dim=1 selects the token axis. Average each column separately within each block.
        # For block 0, (1 + 3 + 5) / 3 = 3 and (2 + 4 + 6) / 3 = 4.
        # For block 1, (2 + 4 + 6) / 3 = 4 and (6 + 9 + 12) / 3 = 9.
        # The result is [[3, 4], [4, 9]] with shape (2, 2). The blocks stay separate.
        #
        # In the usual Wan inversion run, _save_step_batched in inference.py already
        # averaged the tokens. With all 30 Wan 2.1 T2V 1.3B blocks, the file has shape
        # (30, 1, 1536). The mean of one value is that same value, so this line only
        # removes the middle axis. The probe gets (30, 1536) for one video.
        return feat.mean(dim=1), label


# ============================================================================
# Utility: build a probe CSV by scanning an inference output directory
# ============================================================================


def build_probe_csv(
    output_dir: str | Path,
    out_csv: str | Path,
    step: int = 0,
    legacy: bool = False,
) -> pd.DataFrame:
    """Index a run folder into a CSV with ``scene_dir`` and ``label``, keeping the scenes that have both
    ``meta.json`` and ``step_NNNN/block_outputs.pt`` (``legacy``: features directly in the scene folder)."""
    # The CSV is a list of file locations and answers. It does not copy the features.
    output_dir = Path(output_dir)
    # The format 04d adds leading zeros. Step 50 becomes step_0050.
    step_name = f"step_{step:04d}"
    rows = []

    for scene_dir in sorted(output_dir.iterdir()):
        if not scene_dir.is_dir():
            continue
        # For clip_A, look for run/clip_A/meta.json. This file describes the whole clip.
        meta_path = scene_dir / "meta.json"
        # Older runs put the features beside meta.json. Newer runs have a folder per step.
        if legacy:
            feat_dir = scene_dir
        else:
            feat_dir = scene_dir / step_name
        pt_path = feat_dir / "block_outputs.pt"
        # Skip a scene if we cannot pair the requested features with their metadata.
        # Two steps can have different row counts if some files are missing.
        if not (meta_path.exists() and pt_path.exists()):
            continue
        with open(meta_path) as f:
            meta = json.load(f)
        # The CSV column called scene_dir stores feat_dir, including the step folder
        # for a normal run. ProbeDataset can now find the tensor without knowing the step.
        rows.append({"scene_dir": str(feat_dir), "label": int(meta["label"])})

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    tag = "legacy" if legacy else f"step {step}"
    print(f"Wrote {len(df)} scenes ({tag}) to {out_csv}")
    return df


# ============================================================================
# Regression flavour — sibling of ProbeDataset / build_probe_csv for predicting
# continuous targets (e.g. PhyWorld initial conditions [x0, v0]).
# ============================================================================


def build_regress_csv(
    output_dir: str | Path,
    out_csv: str | Path,
    step: int = 0,
    legacy: bool = False,
    target_keys: tuple[str, ...] = ("x0", "v0"),
) -> pd.DataFrame:
    """Like ``build_probe_csv``, but with the regression targets (``x0``, ``v0``) read from
    ``init_conditions`` in each scene's ``meta.json``."""
    # The regression table uses the same feature folders as the classification table.
    # Only the answers change. We need the real starting values from PhyWorld.
    output_dir = Path(output_dir)
    step_name = f"step_{step:04d}"
    rows = []

    for scene_dir in sorted(output_dir.iterdir()):
        if not scene_dir.is_dir():
            continue
        meta_path = scene_dir / "meta.json"
        feat_dir = scene_dir if legacy else scene_dir / step_name
        pt_path = feat_dir / "block_outputs.pt"
        if not (meta_path.exists() and pt_path.exists()):
            continue
        with open(meta_path) as f:
            meta = json.load(f)
        # For example, init_conditions = [2.3, 4.6] gives x0 = 2.3 and v0 = 4.6.
        # Those two numbers come from the dataset. We do not estimate them from the features here.
        ic = meta.get("init_conditions")
        # Skip clips with missing or incomplete targets. A label alone cannot supply x0 and v0.
        if ic is None or len(ic) < len(target_keys):
            continue
        row = {"scene_dir": str(feat_dir)}
        # The order matters. The first name goes with ic[0], the second with ic[1].
        for i, k in enumerate(target_keys):
            row[k] = float(ic[i])
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    tag = "legacy" if legacy else f"step {step}"
    print(f"Wrote {len(df)} regression scenes ({tag}) to {out_csv}")
    return df


class RegressDataset(Dataset):
    """Saved block features of one scene per item, with continuous targets.

    Args:
        csv_path:      CSV with one row per scene.
        scene_dir_col: Column with the folder that holds ``block_outputs.pt``.
        target_cols:   Columns with the regression targets.
    """

    def __init__(
        self,
        csv_path: str | Path,
        scene_dir_col: str = "scene_dir",
        target_cols: tuple[str, ...] = ("x0", "v0"),
    ):
        # Keep the folder list and target rows in the same order so each video keeps its answers.
        df = pd.read_csv(csv_path)
        self.scene_dirs = df[scene_dir_col].tolist()
        self.target_cols = tuple(target_cols)
        # N counts videos and K counts targets. With 100 videos and two targets,
        # self.targets has shape (100, 2). Each row describes one ball launch.
        self.targets = df[list(self.target_cols)].values.astype("float32")  # (N, K)

    def __len__(self) -> int:
        return len(self.scene_dirs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Load one video from the selected step. Use the same idx below to get its targets.
        scene_dir = Path(self.scene_dirs[idx])
        feat = torch.load(scene_dir / "block_outputs.pt", weights_only=True)  # (num_blocks, seq, D)
        if _DEBUG_RANDOM_FEATURES:
            g = torch.Generator().manual_seed(idx)
            feat = torch.randn(feat.shape, generator=g, dtype=feat.dtype)
        # For the example above, target is a tensor with two values, [2.3, 4.6].
        # Every block of this video is evaluated against the same two numbers.
        target = torch.from_numpy(self.targets[idx])
        # The same pooling example from ProbeDataset applies here. If a block has
        # three time points with values [0, 6, 0], their mean is 2. The values [6, 0, 0]
        # also give 2. The mean alone cannot tell us when the peak happened.
        #
        # For a batch of 4 clips and all 30 Wan 1.3B blocks, the DataLoader stacks
        # features into (4, 30, 1536) and targets into (4, 2). In probe_regress.py,
        # x[:, 12, :] selects the 1536 values from block 12 for each of the 4 clips.
        return feat.mean(dim=1), target


# ============================================================================
# CLI timing test
# ============================================================================


# Run this file directly with a classification CSV to measure loading speed.
# This test reads saved features and labels without training a probe.
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Time .pt feature loading")
    parser.add_argument("csv", type=Path, help="Probe CSV (scene_dir, label)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    dataset = ProbeDataset(args.csv)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers)

    print(f"Dataset: {len(dataset)} scenes  |  batch_size={args.batch_size}  |  workers={args.num_workers}")

    # Warm-up
    # Read one batch before starting the timer. The loop below starts a fresh pass.
    _ = next(iter(loader))

    t0 = time.perf_counter()
    n_samples = 0
    for x, y in loader:
        # x holds features and y holds labels. Count the actual videos in each batch
        # because the last batch may contain fewer videos than the requested batch size.
        n_samples += x.shape[0]
    elapsed = time.perf_counter() - t0

    print(f"Loaded {n_samples} samples in {elapsed:.3f}s  ({n_samples / elapsed:.1f} samples/s)")
    print(f"Feature shape: {x.shape}  dtype: {x.dtype}")
