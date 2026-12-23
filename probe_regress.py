#!/usr/bin/env python3
"""
Regression linear probe: one linear head per transformer block and target,
predicting the PhyWorld initial position ``x0`` and velocity ``v0`` from saved
features. Reports MSE, MAE and R² per block.
"""

# What does this file do?
# For a video of a ball, can we read its starting position (x0) and starting
# speed (v0) from the features of a single transformer block?
#
# A linear probe is a small model that learns a weighted sum of the features
# plus a bias. Each block gets two probes, one for x0 and one for v0.
# Only the probes learn here. Wan already ran and its saved features stay fixed.
#
# How to follow the experiment
# 1. RegressionProbeDataModule loads the feature paths and the true answers.
#    It splits the videos into a training set and a validation set.
# 2. RegressionProbeModule.forward makes two predictions from each block.
# 3. training_step measures the errors. Lightning uses them to update the probes.
# 4. on_validation_epoch_end scores each block on videos held out from training.
# 5. The code at the bottom saves scores by block and predictions by video.
#
# A high score tells us what the probe can read from the saved features.
# To tell whether the information came from the video or the prompt, we also
# need to check which numbers were in the prompt when Wan made those features.
#
from __future__ import annotations

import argparse
import logging
import os
from datetime import datetime as dt
from pathlib import Path
from typing import Optional

import lightning as L
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning.pytorch.loggers import WandbLogger
from torch.utils.data import DataLoader, Subset

from data_pipeline.probe_dataset import RegressDataset, build_regress_csv


DEFAULT_WANDB_PROJECT_NAME = "videophys-probe-regress"
# This order is used everywhere below. Column 0 is position and column 1 is speed.
TARGET_COLS = ("x0", "v0")


# ============================================================================
# DataModule — random per-sample split (PhyWorld parabola has no scenario id)
# ============================================================================


class RegressionProbeDataModule(L.LightningDataModule):
    """Data for the regression probe, with a random train/validation split.

    Args:
        run_dir:     Run folder to index (ignored if ``csv_path`` is given).
        csv_path:    Existing regression CSV.
        step:        Inversion step to probe.
        legacy:      Features sit directly in each scene folder.
        val_split:   Fraction of the samples held out for validation.
        batch_size:  DataLoader batch size.
        num_workers: DataLoader worker processes.
        seed:        Seed of the split.
    """

    def __init__(
        self,
        run_dir: Optional[str | Path] = None,
        csv_path: Optional[str | Path] = None,
        step: int = 0,
        legacy: bool = False,
        val_split: float = 0.2,
        batch_size: int = 32,
        num_workers: int = 0,
        seed: int = 42,
    ):
        super().__init__()
        # Use an existing CSV or point to the run folder created by inference.py.
        if csv_path is None and run_dir is None:
            raise ValueError("Provide either csv_path or run_dir")
        self.run_dir = Path(run_dir) if run_dir else None
        self.csv_path = Path(csv_path) if csv_path else None
        self.step = step
        self.legacy = legacy
        self.val_split = val_split
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.seed = seed

        self._train: Optional[Subset] = None
        self._val: Optional[Subset] = None
        self._target_stats: Optional[dict] = None

    def setup(self, stage: Optional[str] = None) -> None:
        # An existing CSV already lists the feature folders. Otherwise we build it here.
        # Older runs keep features directly in each scene folder.
        if self.csv_path is not None:
            csv = self.csv_path
        elif self.legacy:
            csv = self.run_dir / "regress_scenes_legacy.csv"
            build_regress_csv(self.run_dir, csv, legacy=True, target_keys=TARGET_COLS)
        else:
            # For example, step 50 selects the features saved in the step_0050 folders.
            # This step refers to inversion of the whole clip, not frame 50 of the video.
            csv = self.run_dir / f"regress_scenes_step{self.step:04d}.csv"
            build_regress_csv(self.run_dir, csv, step=self.step, target_keys=TARGET_COLS)

        # RegressDataset pairs the block vectors in block_outputs.pt with the two
        # numbers read from init_conditions in meta.json when the CSV was built.
        full = RegressDataset(csv, target_cols=TARGET_COLS)

        # Random split — no scenario grouping needed (each (x0, v0) is unique enough).
        # For 100 videos and val_split=0.2, set aside 20 for validation and train on 80.
        # We split by video, so all blocks of a video stay on the same side of the split.
        n = len(full)
        n_val = max(1, int(round(n * self.val_split)))
        # This seed controls the order of the split. It does not set the starting weights.
        gen = torch.Generator().manual_seed(self.seed)
        order = torch.randperm(n, generator=gen).tolist()
        val_idx = order[:n_val]
        train_idx = order[n_val:]
        self._train = Subset(full, train_idx)
        self._val = Subset(full, val_idx)

        # Stash val-set scene_dirs in iteration order so the per-sample CSV
        # written after validation can be joined back to scenes.
        self.val_scene_dirs = [full.scene_dirs[i] for i in val_idx]

        # Stash per-target training-set statistics — used to centre/scale
        # predictions if you later wire in target standardisation.
        # Compute statistics from training videos only. This script prints them and
        # still trains on the original values of x0 and v0.
        targets = torch.from_numpy(full.targets)
        train_targets = targets[train_idx]
        self._target_stats = {
            "mean": train_targets.mean(dim=0).tolist(),
            "std":  train_targets.std(dim=0).tolist(),
        }
        print(
            f"[RegressionProbeDataModule] split=random  "
            f"train={len(train_idx)}  val={n_val}  "
            f"target_mean={self._target_stats['mean']}  "
            f"target_std={self._target_stats['std']}"
        )

    def train_dataloader(self) -> DataLoader:
        # Shuffle the training examples so batches can change from one epoch to the next.
        return DataLoader(
            self._train, batch_size=self.batch_size,
            shuffle=True, num_workers=self.num_workers,
        )

    def val_dataloader(self) -> DataLoader:
        # Keep validation in the same order as val_scene_dirs for the per-video results.
        return DataLoader(
            self._val, batch_size=self.batch_size,
            shuffle=False, num_workers=self.num_workers,
        )


# ============================================================================
# Lightning module — one Linear(D, 1) head per (block, target)
# ============================================================================


# A head is one small linear layer. Each head sees only the features of its own
# block. This lets us compare how well different blocks predict the same quantity.
class RegressionProbeModule(L.LightningModule):
    """One linear head per block for ``x0`` and one for ``v0``.

    Args:
        num_blocks: Number of blocks in the saved features.
        hidden_dim: Feature dimension.
        lr:         Adam learning rate.
    """

    def __init__(self, num_blocks: int = 30, hidden_dim: int = 1536, lr: float = 1e-3):
        super().__init__()
        self.save_hyperparameters()
        # With 30 blocks, these lists create 30 position heads and 30 speed heads.
        # Each Linear(1536, 1) learns 1536 weights and one bias to produce one number.
        # ModuleList makes these weights visible to PyTorch and the optimizer.
        self.x0_heads = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(num_blocks)])
        self.v0_heads = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(num_blocks)])
        self.num_blocks = num_blocks

        # Buffers for epoch-end R² aggregation.
        # Keep each validation batch so we can compute one R-squared score over all
        # validation videos for each block and target.
        self._val_preds: list[torch.Tensor] = []
        self._val_targets: list[torch.Tensor] = []
        # Final concatenated tensors from the last validation epoch — used
        # after trainer.validate() to dump bootstrap-ready per-sample CSVs.
        self.last_val_preds: Optional[torch.Tensor] = None       # (N, NB, 2)
        self.last_val_targets: Optional[torch.Tensor] = None     # (N, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: ``(B, num_blocks, D)`` → preds ``(B, num_blocks, 2)`` = [x0, v0]."""
        # B counts videos, NB counts saved blocks, and D counts features per block.
        # For example, x has shape (4, 30, 1536). x[:, 12, :] selects a (4, 1536)
        # matrix with the features of block 12 for all four videos.
        #
        # Small example with one video, two blocks, and two features per block.
        # Suppose block 0 has features [2, 1] and block 1 has [1, 3].
        # Each head multiplies the features by its own weights, adds them, then adds a bias.
        # Position head 0 uses weights [1, 1] and bias 0. It predicts 1*2 + 1*1 + 0 = 3.
        # Position head 1 uses weights [1, 0] and bias 1. It predicts 1*1 + 0*3 + 1 = 2.
        # squeeze removes the last size-1 axis. stack puts the block results side by side.
        x0 = torch.stack(
            [self.x0_heads[i](x[:, i, :]).squeeze(-1) for i in range(self.num_blocks)],
            dim=1,
        )
        # The speed heads read the same features with their own weights and biases.
        # Speed head 0 uses [0.5, 2] and bias 1. It predicts 0.5*2 + 2*1 + 1 = 4.
        # Speed head 1 uses [0, 2] and bias 1. It predicts 0*1 + 2*3 + 1 = 7.
        v0 = torch.stack(
            [self.v0_heads[i](x[:, i, :]).squeeze(-1) for i in range(self.num_blocks)],
            dim=1,
        )
        # For our video, the two rows are [[3, 4], [2, 7]]. Each row is [x0, v0].
        # For the full batch, preds[b, i, 1] is the speed predicted by block i for video b.
        return torch.stack([x0, v0], dim=-1)

    def training_step(self, batch, _batch_idx: int) -> torch.Tensor:
        x, y = batch                                 # x: (B, NB, D), y: (B, 2)
        # Calling self(x) runs forward() with the current weights of all heads.
        preds = self(x)                              # (B, NB, 2)
        # Suppose the true pair for our video is [2, 5]. Both blocks share this target.
        # unsqueeze adds a block axis. expand_as lets both blocks use the same answers.
        # For our example, target looks like [[2, 5], [2, 5]].
        target = y.unsqueeze(1).expand_as(preds)
        # Subtract the targets from the predictions. The errors are [[1, -1], [0, 2]].
        # Training uses one mean squared error (MSE) over all videos, blocks, and targets.
        # Here the loss is (1 + 1 + 0 + 4) / 4 = 1.5. Squaring gives larger errors more weight.
        loss = F.mse_loss(preds, target)
        # Mean absolute error (MAE) is (1 + 1 + 0 + 2) / 4 = 1 in this example.
        # We log it to follow training. The function returns only the MSE for learning.
        with torch.no_grad():
            mae = (preds - target).abs().mean()
        self.log("train_loss", loss, prog_bar=True)
        self.log("train_mae",  mae,  prog_bar=True)
        # Lightning uses this loss to calculate gradients and asks Adam to update the heads.
        # Each head has its own weights, so only its own errors contribute to its gradients.
        # For position head 0, the prediction is 3 and the target is 2. The first feature is 2.
        # The gradient for its first weight is 2 * (3 - 2) * 2 / 4 = 1 in this example.
        # The 4 counts all four predictions in the loss. A positive gradient tells Adam
        # to lower this weight on the first update, which brings the prediction closer to 2.
        return loss

    def on_validation_epoch_start(self) -> None:
        # Clear the previous validation results before collecting a new set of predictions.
        self._val_preds = []
        self._val_targets = []

    def validation_step(self, batch, _batch_idx: int) -> None:
        # Use the trained heads on held-out videos. This step does not update the weights.
        x, y = batch
        preds = self(x)                                              # (B, NB, 2)
        target = y.unsqueeze(1).expand_as(preds)
        loss = F.mse_loss(preds, target)
        self.log("val_loss", loss, prog_bar=True)
        # Move the results to CPU memory for scoring after the last validation batch.
        self._val_preds.append(preds.detach().cpu())
        self._val_targets.append(y.detach().cpu())

    def on_validation_epoch_end(self) -> None:
        if not self._val_preds:
            return
        # Join batches along the video axis. N now counts all validation videos here.
        # Computing R-squared on these combined predictions uses one mean for the whole set.
        preds   = torch.cat(self._val_preds,   dim=0)               # (N, NB, 2)
        targets = torch.cat(self._val_targets, dim=0)               # (N, 2)
        # Stash for post-fit access; the last call (the final trainer.validate)
        # is what gets dumped.
        self.last_val_preds = preds
        self.last_val_targets = targets
        N, NB, _ = preds.shape

        # Score each target separately. First use all x0 values, then repeat for v0.
        # Unlike train_loss, each score below measures one target from one block.
        for d, name in enumerate(TARGET_COLS):
            # Validation example for x0 in three videos. Let the true values be [2, 4, 6].
            # Their mean is 4. A simple baseline would predict 4 for every video.
            t = targets[:, d]
            # t_var is the SUM of squared errors for that baseline, not an average.
            # (2 - 4)^2 + (4 - 4)^2 + (6 - 4)^2 = 8.
            # clamp avoids division by zero. If all targets are identical, the usual
            # R-squared comparison with the mean is undefined.
            t_var = ((t - t.mean()) ** 2).sum().clamp(min=1e-12)
            for k in range(NB):
                # Suppose block k predicts [3, 4, 4]. The errors p - t are [1, 0, -2].
                # The next block will be compared with the same true values.
                p = preds[:, k, d]
                err = p - t
                # MSE averages the squared errors. (1 + 0 + 4) / 3 = 1.67, rounded.
                mse = (err ** 2).mean().item()
                # MAE averages the absolute errors. (1 + 0 + 2) / 3 = 1.
                # For x0 in meters, MAE is in meters and MSE is in square meters.
                mae = err.abs().mean().item()
                # Add the squared errors without dividing by 3. Here ss_res = 1 + 0 + 4 = 5.
                ss_res = (err ** 2).sum()
                # R-squared compares our squared error with the mean baseline.
                # Here R^2 = 1 - 5 / 8 = 0.375. This block reduced squared error by 37.5%.
                # With varying targets, 1 means perfect predictions, 0 ties the mean baseline,
                # and a negative score means the mean baseline had less squared error.
                r2 = (1.0 - ss_res / t_var).item()
                # Save separate names such as val_x0_mae_block_02 so we can compare blocks later.
                self.log(f"val_{name}_mse_block_{k:02d}", mse)
                self.log(f"val_{name}_mae_block_{k:02d}", mae)
                self.log(f"val_{name}_r2_block_{k:02d}",  r2)

    def configure_optimizers(self):
        # Adam uses the gradients and the learning rate to adjust the linear weights
        # and biases. Its parameter list contains the probe heads. Wan is never loaded here.
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)


# ============================================================================
# Wandb / run name (mirror of probe_pairwise.py)
# ============================================================================


# Use the job ID or the current time to tell different training runs apart.
def generate_run_name(config) -> str:
    model_type = getattr(config, "model_type", "linear_probe_regress")
    dataset = getattr(config, "dataset", "phyworld")
    job_id = os.environ.get("SLURM_JOB_ID", dt.now().strftime("%Y%m%d_%H%M%S"))
    return f"{model_type}_{dataset}_{job_id}"


def setup_wandb(config, run_name: str, logger) -> Optional[WandbLogger]:
    # The --no-wandb flag skips online logging. The local results are still written.
    if not getattr(config, "wandb", True):
        logger.info("Wandb disabled, skipping wandb setup")
        return None
    project_name = (
        getattr(config, "wandb_project", None)
        or os.environ.get("WANDB_PROJECT")
        or DEFAULT_WANDB_PROJECT_NAME
    )
    logger.info(f"Setting up wandb on project {project_name} with run {run_name}")
    return WandbLogger(project=project_name, name=run_name)


# ============================================================================
# CLI
# ============================================================================


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s – %(message)s")
    _log = logging.getLogger(__name__)

    parser = argparse.ArgumentParser(
        description="Linear regression probe (one head per block × target)."
    )

    # Pick one data source. Use --run-dir for an inference run or --csv for a ready table.
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--run-dir", type=Path, metavar="DIR")
    src.add_argument("--csv", type=Path, metavar="CSV")

    # Model
    # Match these sizes to the saved features. If only three blocks were saved,
    # use three heads per target and keep track of the original block numbers.
    parser.add_argument("--num-blocks", type=int, default=30)
    parser.add_argument("--hidden-dim", type=int, default=1536)
    parser.add_argument("--lr", type=float, default=1e-3)

    # Data
    parser.add_argument("--step", type=int, default=0)
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)

    # Trainer
    # One epoch is one pass over the training set. Each batch gives an update.
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--num-nodes", type=int, default=1)

    # Wandb
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--wandb-project", type=str, default=None)
    parser.add_argument("--dataset", type=str, default="phyworld")

    args = parser.parse_args()
    args.wandb = not args.no_wandb
    args.model_type = "linear_probe_regress"

    run_name = generate_run_name(args)
    wandb_logger = setup_wandb(args, run_name, _log)
    loggers_to_use = [wandb_logger] if wandb_logger else []

    # The data module provides batches. The model below learns from those batches.
    dm = RegressionProbeDataModule(
        run_dir=args.run_dir,
        csv_path=args.csv,
        step=args.step,
        legacy=args.legacy,
        val_split=args.val_split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    model = RegressionProbeModule(
        num_blocks=args.num_blocks,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
    )

    accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    results_dir = args.run_dir if args.run_dir else args.csv.parent

    # A checkpoint saves the learned probe state. The CSV files below store scores
    # and predictions so we can inspect the results without loading the checkpoint.
    checkpoint_cb = L.pytorch.callbacks.ModelCheckpoint(
        dirpath=results_dir,
        filename=f"probe_regress_step{args.step:04d}_last",
        save_last=True,
        every_n_epochs=1,
    )

    trainer = L.Trainer(
        max_epochs=args.max_epochs,
        accelerator=accelerator,
        devices=args.devices,
        num_nodes=args.num_nodes,
        logger=loggers_to_use or True,
        log_every_n_steps=1,
        callbacks=[checkpoint_cb],
    )
    # fit runs the training loop. Lightning calls training_step for each batch
    # and handles the gradient calculations and optimizer updates automatically.
    trainer.fit(model, datamodule=dm)

    _log.info("Running final validation...")
    # Evaluate the final weights again on the validation split. These scores come
    # from the same validation videos used during training to monitor progress.
    val_results = trainer.validate(model, datamodule=dm)
    metrics = val_results[0] if val_results else {}

    # Per-block, per-target table → txt + csv (mirrors probe_pairwise output)
    results_file = results_dir / f"probe_regress_results_step{args.step:04d}.txt"
    csv_file     = results_dir / f"probe_regress_results_step{args.step:04d}.csv"

    rows = []
    # One row per block, with MSE, MAE, and R-squared for each of the two targets.
    for i in range(args.num_blocks):
        row = {"block": i}
        for d in TARGET_COLS:
            row[f"{d}_mse"] = metrics.get(f"val_{d}_mse_block_{i:02d}", float("nan"))
            row[f"{d}_mae"] = metrics.get(f"val_{d}_mae_block_{i:02d}", float("nan"))
            row[f"{d}_r2"]  = metrics.get(f"val_{d}_r2_block_{i:02d}",  float("nan"))
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(csv_file, index=False)

    with open(results_file, "w") as f:
        f.write("Probe regression training results\n")
        f.write(f"{'=' * 60}\n")
        f.write(f"Run dir:    {args.run_dir}\n")
        f.write(f"CSV:        {args.csv}\n")
        f.write(f"Step:       {args.step}\n")
        f.write(f"Targets:    {list(TARGET_COLS)}\n")
        f.write(f"Epochs:     {args.max_epochs}\n")
        f.write(f"LR:         {args.lr}\n")
        f.write(f"Batch size: {args.batch_size}\n")
        f.write(f"Val split:  {args.val_split} (random)\n")
        f.write(f"Seed:       {args.seed}\n")
        f.write(f"\n{'=' * 60}\n")
        f.write(f"Final validation\n")
        f.write(f"{'=' * 60}\n")
        f.write(f"val_loss: {metrics.get('val_loss', float('nan')):.4f}\n\n")

        header = f"{'Block':<8}"
        for d in TARGET_COLS:
            header += f" {d+' MSE':>10} {d+' MAE':>10} {d+' R²':>10}"
        f.write(header + "\n")
        f.write("-" * len(header) + "\n")
        for i in range(args.num_blocks):
            line = f"block_{i:02d}"
            for d in TARGET_COLS:
                line += (
                    f" {metrics.get(f'val_{d}_mse_block_{i:02d}', float('nan')):>10.4f}"
                    f" {metrics.get(f'val_{d}_mae_block_{i:02d}', float('nan')):>10.4f}"
                    f" {metrics.get(f'val_{d}_r2_block_{i:02d}',  float('nan')):>10.4f}"
                )
            f.write(line + "\n")

        f.write(f"\n{'=' * 60}\n")
        # Pick the highest validation R-squared separately for position and speed.
        # For example, block 4 may be best for x0 while block 12 is best for v0.
        # This selection uses validation scores. There is no separate test split here.
        for d in TARGET_COLS:
            r2s = [metrics.get(f"val_{d}_r2_block_{i:02d}", float("nan")) for i in range(args.num_blocks)]
            best_i = max(range(len(r2s)),
                         key=lambda i: -1e9 if r2s[i] != r2s[i] else r2s[i])
            f.write(f"Best block for {d}: block_{best_i:02d}  R²={r2s[best_i]:.4f}\n")

    _log.info(f"Results written to {results_file}")
    _log.info(f"Curve CSV written to {csv_file}")

    # ── Bootstrap-ready raw outputs ─────────────────────────────────────────
    # One row per val sample × target. Columns: scene_dir, target, true,
    # block_00_pred, ..., block_NN_pred. Figures bootstrap by resampling rows
    # within a target and recomputing R² / MAE / MSE on each resample.
    if model.last_val_preds is not None and model.last_val_targets is not None:
        preds = model.last_val_preds.numpy()                          # (N, NB, 2)
        targs = model.last_val_targets.numpy()                        # (N, 2)
        scene_dirs = dm.val_scene_dirs
        N = preds.shape[0]
        assert len(scene_dirs) == N, (
            f"val_scene_dirs ({len(scene_dirs)}) != #val samples ({N})"
        )

        # Each video gives two rows, one for x0 and one for v0. For 20 validation
        # videos, this file has 40 rows. Each row lets us compare all blocks with one answer.
        rows = []
        for d, name in enumerate(TARGET_COLS):
            for n in range(N):
                row = {
                    "scene_dir": scene_dirs[n],
                    "target": name,
                    "true": float(targs[n, d]),
                }
                for k in range(args.num_blocks):
                    row[f"block_{k:02d}_pred"] = float(preds[n, k, d])
                rows.append(row)

        per_sample_csv = (
            results_dir / f"probe_regress_persample_step{args.step:04d}.csv"
        )
        pd.DataFrame(rows).to_csv(per_sample_csv, index=False)
        _log.info(f"Per-sample CSV written to {per_sample_csv}")
    else:
        _log.warning("No validation predictions to dump for per-sample CSV.")
