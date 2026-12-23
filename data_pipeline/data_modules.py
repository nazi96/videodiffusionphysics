"""
IntPhys dataset (one folder of PNG frames per scene), the collate function
shared by all video datasets, and a LightningDataModule.
"""

# What does this file do?
# It prepares video clips for inference.py. A batch is a group of clips that Wan
# can process together. To stack them in one tensor, we need the same number
# of frames, height, and width for every clip in the group.
#
# This file has two main jobs.
# - IntPhysDataset reads one IntPhys scene from a folder of PNG images.
# - collate_intphys prepares a batch. IntPhys, InfLevel, and PhyWorld share this step.
#
# Where does the batch go?
# In run_inversion(), inference.py sends the frames to the video encoder (VAE)
# and the prompts to the text encoder. It keeps the paths and labels with the results.
# Wan extracts features later, after this file has prepared the inputs.
#
# How to follow one video through this file
# 1. IntPhysDataset reads a CSV. Each row describes one scene.
# 2. dataset[i] calls __getitem__ to load that scene and its label.
# 3. The DataLoader sends a list of samples to collate_intphys to make one batch.
# For PhyWorld, start at collate_intphys. phyworld_dataset.py loads the videos.
from __future__ import annotations

import os
import random
import sys
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
from diffusers.utils import export_to_video
from PIL import Image
from pytorch_lightning.utilities.rank_zero import rank_zero_only
from torch.utils.data import DataLoader, Dataset, IterableDataset
from torchvision.transforms import v2


# ============================================================================
# Helpers
# ============================================================================


# When several processes run the same code, only one prints the message.
@rank_zero_only
def print0(*args, **kwargs):
    """Print on the rank-0 process only."""
    print(*args, **kwargs)


# This helper works on one clip at a time. For example, two clips can both end up
# with 5 frames even if the ball lands in frame 2 of one clip and frame 4 of the other.
# Matching clip lengths does not line up the events inside the clips.
def resize_and_time_align(
    images: torch.Tensor,
    t_target: int,
    transform,
) -> torch.Tensor:
    """Bring a ``(C, T, H, W)`` video to ``t_target`` frames (uniform subsampling, or repeating the
    last frame when it is too short) and apply the spatial ``transform``."""
    # C counts color channels, T counts frames, and H and W give the height and width.
    # T is the number of frames we have. t_target is the number we want in the batch.
    C, T, H, W = images.shape

    # --- temporal alignment ---------------------------------------------------
    if T == t_target:
        pass  # nothing to do
    elif T > t_target:
        # For example, keeping 3 of 9 frames gives indices [0, 4, 8].
        # In images[:, indices], the colon keeps all colors and indices selects times.
        indices = torch.linspace(0, T - 1, t_target).long()
        images = images[:, indices]
    else:
        # pad by repeating the last frame
        # If T is 3 and t_target is 5, use [0, 1, 2, 2, 2].
        # The last two frames repeat the same image, so they add no new motion.
        pad_indices = torch.tensor(
            list(range(T)) + [T - 1] * (t_target - T)
        )
        images = images[:, pad_indices]

    # --- spatial transform ----------------------------------------------------
    # torchvision v2 transforms handle arbitrary leading dimensions,
    # so (C, T, H, W) is processed correctly without looping over frames.
    images = transform(images)

    return images  # (C, T_target, H_out, W_out)


# For the PhyWorld experiment, follow these calls.
# 1. inference.py chooses the output size and frame count in build_dataloader().
# 2. The loader passes a list of samples to collate_phyworld() in phyworld_dataset.py.
# 3. collate_phyworld() calls the function below to prepare the common fields.
# 4. It then adds init_conditions and trajectory to the returned dictionary.
def collate_intphys(
    samples: List[Dict],
    resolution_options: List[tuple],
    frame_count_options: List[int],
) -> Optional[Dict]:
    """Collate samples into ``images`` ``(B, C, T, H, W)`` float in [0, 1] (``None`` if no frames were
    loaded), ``paths``, ``labels`` and ``prompts``, at a resolution and frame count drawn from the options."""
    # Each entry in samples describes one video. PhyWorld also calls this function,
    # then adds the starting values and the ball's path to the batch it gets back.
    if not samples:
        return None

    # Choose one size and one length for the whole batch so the clips fit together.
    # inference.py passes one option for each, so every batch gets the requested size and length.
    w_target, h_target = random.choice(resolution_options)
    t_target = random.choice(frame_count_options)

    # Each option lists width first, but CenterCrop expects height first.
    # Resize scales the shorter side to h_target and keeps the original proportions.
    # CenterCrop takes the middle of the image and pads with zeros if the image is too small.
    transform = v2.Compose([
        v2.Resize(h_target, antialias=True),
        v2.CenterCrop((h_target, w_target)),
    ])

    # images is None when load_images=False (e.g. T2V generation needs only prompts)
    # The first sample decides which branch runs for the whole batch.
    # All samples in a batch should have frames, or all should have images set to None.
    if samples[0]["images"] is not None:
        # stack adds a new first axis, B, for the number of videos.
        # Two RGB clips with 5 frames each give a batch of shape (2, 3, 5, H, W).
        images = torch.stack(
            [resize_and_time_align(s["images"], t_target, transform) for s in samples],
            dim=0,
        )  # (B, C, T, H, W) uint8
        # For example, a pixel value of 128 becomes 128 / 255, or about 0.502.
        images = images.float() / 255.0  # → float32 [0, 1], cast once per batch
    else:
        images = None

    # The order stays the same. For example, labels[1] and paths[1] describe the second sample.
    # Each sample has one "prompt". The batch stores the list under "prompts".
    paths = [s["paths"] for s in samples]
    labels = torch.tensor([s["labels"] for s in samples], dtype=torch.long)
    prompts = [s["prompt"] for s in samples]

    # Example with two RGB clips, 5 frames each, resized to 256 by 256 pixels.
    # batch["images"] has shape (2, 3, 5, 256, 256).
    # batch["images"][1, :, 0] gives the first RGB frame of the second clip.
    # batch["prompts"][1], batch["paths"][1], and batch["labels"][1] belong to that clip.
    return {"images": images, "paths": paths, "labels": labels, "prompts": prompts}


def worker_init_fn(_) -> None:
    """Seed each DataLoader worker differently for reproducible randomness."""
    # A worker is a process that loads data. Its ID tells us which worker is running.
    worker_info = torch.utils.data.get_worker_info()
    dataset = worker_info.dataset
    worker_id = worker_info.id

    if isinstance(dataset, IterableDataset):
        # This branch assigns a range of IDs to each worker. IntPhysDataset skips it
        # because the DataLoader asks for each IntPhys scene by index.
        split_size = dataset.num_records // worker_info.num_workers
        dataset.sample_ids = dataset.valid_ids[
            worker_id * split_size : (worker_id + 1) * split_size
        ]

    # The worker ID helps each worker generate a different sequence of random choices.
    current_id = np.random.choice(len(np.random.get_state()[1]), 1)
    np.random.seed(np.random.get_state()[1][current_id] + worker_id)


# ============================================================================
# Dataset
# ============================================================================


# The CSV tells us which scene to load. The PNG files hold the actual pixels.
# For example, a row with videoid O1/01/2 points to frames in O1/01/2/scene/.
# In the PhyWorld experiment, PhyWorldParabolaDataset takes the place of this class.
class IntPhysDataset(Dataset):
    """IntPhys scenes, each loaded from the PNG frames in ``<scene_dir>/scene/``.

    Args:
        data_dir:           Root directory of the dataset.
        meta_path:          CSV with ``videoid`` (scene folder relative to
                            ``data_dir``), ``label`` (1 = plausible) and an
                            optional ``prompt`` column.
        data_frac:          Fraction of the rows to use.
        is_strict_loading:  Raise on a load failure instead of falling back to
                            a black placeholder.
        skip_missing_files: Draw another scene when one is missing.
        resolution_options: List of ``(width, height)``. The last entry sizes
                            the placeholder; the collate function does the
                            actual resize.
        max_frames:         ``None`` loads all frames, ``1`` the first frame,
                            ``0`` none (``images`` is ``None``, prompts only).
    """

    def __init__(
        self,
        data_dir: str,
        meta_path: str,
        data_frac: float = 1.0,
        is_strict_loading: bool = False,
        skip_missing_files: bool = True,
        resolution_options: Optional[List[tuple]] = None,
        max_frames: Optional[int] = None,
    ):
        if not resolution_options:
            raise ValueError(
                "IntPhysDataset requires resolution_options to be set explicitly, "
                "e.g. resolution_options=[(width, height)]. "
                "This ensures the data resolution matches the pipeline."
            )

        super().__init__()

        self.data_dir = data_dir
        self.meta_path = meta_path
        self.data_frac = data_frac
        self.is_strict_loading = is_strict_loading
        self.skip_missing_files = skip_missing_files
        self.resolution_options = resolution_options
        # default_res sets the size of a black frame if loading fails.
        # For a real video, collate_intphys chooses the output size later.
        self.default_res = self.resolution_options[-1]
        self.max_frames = max_frames
        self.missing_files: List[str] = []

        print0(
            f"[bold yellow][IntPhysDataset][/bold yellow] "
            f"data_dir={self.data_dir}  meta={self.meta_path}"
        )

        # Read the table now. The PNG files stay on disk until we ask for a scene.
        self._load_metadata()

    # ── metadata ─────────────────────────────────────────────────────────────

    def _load_metadata(self) -> None:
        metadata = pd.read_csv(
            self.meta_path,
            on_bad_lines="skip",
            encoding="utf-8",
            engine="python",
            sep=",",
        )

        # For example, data_frac=0.1 picks about 10% of the rows at random.
        if self.data_frac < 1.0:
            metadata = metadata.sample(frac=self.data_frac).reset_index(drop=True)

        # We need videoid to find the frames and label to know the correct answer.
        metadata.dropna(subset=["videoid", "label"], inplace=True)

        # Ensure prompt column exists (fill with empty string when absent)
        if "prompt" not in metadata.columns:
            metadata["prompt"] = ""

        self.metadata = metadata

        print0(
            f"[bold yellow][IntPhysDataset][/bold yellow] "
            f"Loaded {len(self.metadata)} scene(s)"
        )

    # ── path helpers ─────────────────────────────────────────────────────────

    def _get_scene_dir(self, sample: pd.Series) -> str:
        """Return the absolute path to the IntPhys scene leaf directory."""
        # For example, data_dir="/data/dev" and videoid="O1/01/2" give "/data/dev/O1/01/2".
        rel_path = str(sample["videoid"])
        return os.path.join(self.data_dir, rel_path)

    def _load_scene_frames(self, scene_dir: str) -> torch.Tensor:
        """Load the PNG frames of a scene as a ``(C, T, H, W)`` uint8 tensor (the first ``max_frames`` if set)."""
        png_dir = os.path.join(scene_dir, "scene")
        # Files are sorted by name. Names like 001.png, 002.png, and 010.png keep time order.
        png_files = sorted(Path(png_dir).glob("*.png"))

        # max_frames limits how many files we read from the start of the clip.
        # Later, t_target controls how many frames from that clip go into the batch.
        if self.max_frames is not None:
            png_files = png_files[: self.max_frames]

        frames: List[torch.Tensor] = []
        for p in png_files:
            img = Image.open(p).convert("RGB")
            arr = np.array(img, dtype=np.uint8)  # (H, W, 3) uint8 – 4x lighter than float32
            # Move the three color channels from the last axis to the first axis of each frame.
            frames.append(torch.from_numpy(arr).permute(2, 0, 1))  # (C, H, W) uint8

        # (T, C, H, W) → (C, T, H, W)
        # For 5 frames, stack gives (5, 3, H, W). Swapping the first two axes gives (3, 5, H, W).
        return torch.stack(frames, dim=0).permute(1, 0, 2, 3)

    # ── Dataset interface ─────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.metadata)

    def __getitem__(self, item: int) -> Dict:
        # For example, dataset[2] reads the third row because counting starts at 0.
        # The % operator wraps the index around. With 5 rows, index 6 becomes 1.
        item = item % len(self.metadata)
        sample = self.metadata.iloc[item]

        scene_dir = self._get_scene_dir(sample)
        # In IntPhys, 1 means the event is physically possible and 0 means it is impossible.
        label = int(sample["label"])
        width, height = self.default_res

        # inference.py requests all frames for inversion, the first frame for image-to-video
        # generation, and no frames when it only needs text to generate a video.
        imgs = None
        if self.max_frames != 0:  # 0 means "no frames needed" (e.g. T2V generation)
            try:
                png_dir = os.path.join(scene_dir, "scene")
                if not os.path.isdir(png_dir):
                    raise FileNotFoundError(f"scene/ directory not found: {png_dir}")

                imgs = self._load_scene_frames(scene_dir)  # (C, T, H, W) uint8

            except Exception as exc:
                if scene_dir not in self.missing_files:
                    self.missing_files.append(scene_dir)

                # FileNotFoundError goes to the fallback below. Strict mode raises other errors.
                if not isinstance(exc, FileNotFoundError):
                    if self.is_strict_loading:
                        raise
                    print0(
                        f"[bold yellow][IntPhysDataset][/bold yellow] "
                        f"Load error for {scene_dir}: {exc}"
                    )

                # A retry loads a whole sample, including its own path and label.
                # The same scene can appear more than once if a random retry picks it again.
                if self.skip_missing_files:
                    print0(
                        f"[bold yellow][IntPhysDataset][/bold yellow] "
                        f"Missing/corrupt scene {scene_dir}. Re-sampling."
                    )
                    return self.__getitem__(np.random.randint(len(self)))

                # Fall back to a black video (1 frame placeholder, uint8)
                print0(
                    "[bold yellow][IntPhysDataset][/bold yellow] "
                    "Using black-frame placeholder."
                )
                # A single black RGB frame is enough. The batch function can repeat it to reach t_target.
                imgs = torch.zeros(3, 1, height, width, dtype=torch.uint8)

        prompt = str(sample.get("prompt", "") or "")
        # This is one sample. The DataLoader collects several of these dictionaries
        # and passes them to collate_intphys as the list called samples.
        return {"images": imgs, "paths": scene_dir, "labels": label, "prompt": prompt}


# ============================================================================
# LightningDataModule
# ============================================================================


# This class builds training and validation loaders for Lightning.
# inference.py builds its own DataLoader, so you can skip this class when tracing Wan.
class IntPhysDataModule(pl.LightningDataModule):
    """LightningDataModule around ``IntPhysDataset``.

    Args:
        config: Dict with ``batch_size``, ``num_workers``, ``pin_memory``,
                ``drop_last``, ``persistent_workers`` and a ``dataset_params``
                dict holding ``data_dir``, ``train_meta_path``, an optional
                ``val_meta_path``, ``resolution_options``,
                ``frame_count_options`` and the ``IntPhysDataset`` options.
    """

    def __init__(self, config: dict):
        super().__init__()
        self.config = config or {}

        # batch_size counts videos per batch. num_workers counts processes that load them.
        # With zero workers, the main process loads the videos itself.
        self.batch_size = self.config.get("batch_size", 1)
        self.num_workers = self.config.get("num_workers", 0)
        self.pin_memory = self.config.get("pin_memory", True)
        self.drop_last = self.config.get("drop_last", False)
        self.persistent_workers = self.config.get(
            "persistent_workers", self.num_workers > 0
        )

        # The outer config controls the loader. dataset_params tells it where to find the data
        # and which video sizes and frame counts it can use.
        ds_params = self.config.get("dataset_params") or {}
        self.data_dir = ds_params["data_dir"]
        self.train_meta_path = ds_params["train_meta_path"]

        self.data_frac = ds_params.get("data_frac", 1.0)
        self.is_strict_loading = ds_params.get("is_strict_loading", False)
        self.skip_missing_files = ds_params.get("skip_missing_files", True)
        if "resolution_options" not in ds_params:
            raise ValueError(
                "IntPhysDataModule config must include dataset_params.resolution_options, "
                "e.g. resolution_options: [[832, 480]]"
            )
        if "frame_count_options" not in ds_params:
            raise ValueError(
                "IntPhysDataModule config must include dataset_params.frame_count_options, "
                "e.g. frame_count_options: [81]"
            )
        self.resolution_options = ds_params["resolution_options"]
        self.frame_count_options = ds_params["frame_count_options"]

        self.train_set: Optional[IntPhysDataset] = None
        self.val_set: Optional[IntPhysDataset] = None

    def setup(self, stage: Optional[str] = None) -> None:
        # For training, use the rows listed in train_meta_path.
        if stage in (None, "fit", "train"):
            self.train_set = IntPhysDataset(
                data_dir=self.data_dir,
                meta_path=self.train_meta_path,
                data_frac=self.data_frac,
                is_strict_loading=self.is_strict_loading,
                skip_missing_files=self.skip_missing_files,
                resolution_options=self.resolution_options,
            )

        ds_params = self.config.get("dataset_params") or {}
        # Validation needs its own CSV. This method does not split the training rows for us.
        val_meta_path = ds_params.get("val_meta_path")
        if val_meta_path:
            self.val_set = IntPhysDataset(
                data_dir=self.data_dir,
                meta_path=val_meta_path,
                data_frac=ds_params.get("val_data_frac", 1.0),
                is_strict_loading=self.is_strict_loading,
                skip_missing_files=self.skip_missing_files,
                resolution_options=self.resolution_options,
            )

    # A loader needs a function that accepts just one list of samples.
    # Here we give it the same batch preparation function for training and validation.
    def _make_collate(self) -> callable:
        # partial remembers both sets of options. The DataLoader only needs to supply samples.
        return partial(
            collate_intphys,
            resolution_options=self.resolution_options,
            frame_count_options=self.frame_count_options,
        )

    def train_dataloader(self) -> DataLoader:
        assert self.train_set is not None, (
            "Call setup('fit') or setup(None) before requesting train_dataloader."
        )
        # Training shuffles the scene order. If drop_last is True, it skips a short final batch.
        return DataLoader(
            self.train_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            worker_init_fn=worker_init_fn if self.num_workers > 0 else None,
            prefetch_factor=4 if self.num_workers > 0 else None,
            collate_fn=self._make_collate(),
            pin_memory=self.pin_memory,
            drop_last=self.drop_last,
            persistent_workers=self.persistent_workers,
        )

    def val_dataloader(self) -> Optional[DataLoader]:
        if self.val_set is None:
            return None
        # Validation keeps the CSV order and includes the last batch even if it is smaller.
        return DataLoader(
            self.val_set,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            worker_init_fn=worker_init_fn if self.num_workers > 0 else None,
            prefetch_factor=4 if self.num_workers > 0 else None,
            collate_fn=self._make_collate(),
            pin_memory=self.pin_memory,
            drop_last=False,
            persistent_workers=self.persistent_workers,
        )


# ============================================================================
# Standalone test
# ============================================================================

# Run this module directly to check the data without loading Wan.
# The saved video shows what the frames look like after resizing and time alignment.
if __name__ == "__main__":
    """Load one batch and save its first sample as an mp4."""
    if len(sys.argv) < 6:
        print(
            "Usage: python -m data_pipeline.data_modules "
            "<data_dir> <meta_csv> <width> <height> <num_frames> [output.mp4]"
        )
        sys.exit(1)

    data_dir   = sys.argv[1]
    meta_csv   = sys.argv[2]
    width      = int(sys.argv[3])
    height     = int(sys.argv[4])
    num_frames = int(sys.argv[5])
    out_path   = sys.argv[6] if len(sys.argv) > 6 else "test_batch.mp4"

    # ── build dataset & loader (no Lightning, just plain DataLoader) ──────────
    dataset = IntPhysDataset(
        data_dir=data_dir,
        meta_path=meta_csv,
        skip_missing_files=True,
        resolution_options=[(width, height)],
    )

    # Each list has just one choice, so this test always uses the size and length you requested.
    collate = partial(
        collate_intphys,
        resolution_options=[(width, height)],
        frame_count_options=[num_frames],
    )

    loader = DataLoader(dataset, batch_size=2, shuffle=False, collate_fn=collate)

    # ── fetch one batch ───────────────────────────────────────────────────────
    # iter(loader) starts reading batches. next takes just the first one.
    # To inspect the link between loading and batching, compare dataset[0]["images"].shape
    # with batch["images"][0].shape below. The first shows the original clip size.
    # The second shows the size and frame count requested on the command line.
    batch = next(iter(loader))
    images = batch["images"]   # (B, C, T, H, W)  float in [0, 1]
    labels = batch["labels"]   # (B,)
    paths  = batch["paths"]

    print(f"Batch images shape : {images.shape}")
    print(f"Batch labels       : {labels.tolist()}")
    print(f"Scene paths        : {paths}")

    # ── save first sample as mp4 ──────────────────────────────────────────────
    # images[0]: (C, T, H, W) → per-frame (H, W, C) uint8 PIL Images
    # Index 0 picks the first video in the batch. The time axis is now at index 1.
    video_tensor = images[0]              # (C, T, H, W)
    T = video_tensor.shape[1]

    pil_frames = []
    for t in range(T):
        # Keep all colors and pixels at time t. Convert pixel values back from [0, 1]
        # to whole numbers in [0, 255] and put the RGB channels last for the image file.
        frame = video_tensor[:, t, :, :]  # (C, H, W)
        frame_uint8 = (frame * 255).clamp(0, 255).byte()
        frame_np = frame_uint8.permute(1, 2, 0).numpy()  # (H, W, C)
        pil_frames.append(Image.fromarray(frame_np, mode="RGB"))

    # At 10 frames per second, 50 frames play for 5 seconds in this preview.
    export_to_video(pil_frames, out_path, fps=10)
    print(f"\nSaved {T}-frame video (label={labels[0].item()}) to {out_path}")
