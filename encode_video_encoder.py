#!/usr/bin/env python3
"""
Baseline encoders: runs a Hugging Face video encoder (V-JEPA 2, VideoMAE) over
a dataset and saves the output of every block in the layout the probes read.
"""

# What does this script do?
# It turns a video into a set of feature vectors, one from each encoder block
# and one from the encoder's final output. Later, a probe can use each vector
# to test how much it tells us about the physics in the video.
#
# Follow one clip through run_encoding below.
# 1. Prepare the frames and run a pretrained video encoder once.
# 2. Use models/block_capture.py to record the hidden states as each block
#    finishes. We get every block's features from this one forward pass.
# 3. Average the tokens within each output and save the vectors for the probe.
#
# How does this compare with inference.py?
# Here the encoder sees only video pixels. The prompt and label go into
# meta.json. In the Wan text-to-video inversion path in inference.py, Wan
# uses video latents and prompt embeddings at a series of noise levels.
# It can record the same block at several steps and also saves noise_latent.pt.
# This encoder has no inversion steps. We use the same file layout so the
# same probe code can read features from either experiment.
#
from __future__ import annotations

import argparse
import json
import logging
from functools import partial
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModel

from data_pipeline.data_modules import IntPhysDataset, collate_intphys
from data_pipeline.inflevel_dataset import InfLevelDataset
from data_pipeline.phyworld_dataset import (
    PhyWorldParabolaDataset, collate_phyworld,
)
from models.block_capture import (
    capture_forward_hooks,
    find_transformer_blocks,
    get_blocks_by_path,
)


logger = logging.getLogger(__name__)


DATASET_CLASSES = {
    "intphys": IntPhysDataset,
    "inflevel": InfLevelDataset,
    "phyworld": PhyWorldParabolaDataset,
}

# ImageNet stats — standard for ViT-based video encoders
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1, 1)


# ============================================================================
# Model loading
# ============================================================================


def load_encoder(ckpt: str, device: str, dtype: torch.dtype):
    """Load any HuggingFace video encoder via ``AutoModel``."""
    logger.info(f"Loading encoder from {ckpt}  dtype={dtype}  device={device}")
    # Load the checkpoint once for the whole dataset. eval() switches layers
    # such as dropout to evaluation mode. The loop freezes the weights so
    # we can measure what the pretrained encoder already learned.
    model = AutoModel.from_pretrained(ckpt, torch_dtype=dtype)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# ============================================================================
# Video preprocessing
# ============================================================================


def preprocess_video(
    video: torch.Tensor,       # (C, T, H, W) in [0, 1]
    num_frames: int,
    image_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Subsample to ``num_frames``, resize to ``image_size`` and ImageNet-normalize.
    Returns a ``(1, C, T, H, W)`` tensor."""
    C, T, H, W = video.shape

    # If we need 3 of 5 frames, linspace selects indices [0, 2, 4].
    # With 3 available frames and 5 requested, converting the evenly spaced
    # positions to integers gives [0, 0, 1, 1, 2]. Some frames repeat.
    if T != num_frames:
        idx = torch.linspace(0, T - 1, num_frames).long()
        video = video[:, idx]

    if (H, W) != (image_size, image_size):
        # Move time to the front so interpolate treats each frame as a separate
        # image. Only height and width change. Then move channels back to the front.
        video = video.permute(1, 0, 2, 3).contiguous()   # (T, C, H, W)
        video = F.interpolate(
            video, size=(image_size, image_size),
            mode="bilinear", align_corners=False,
        )
        video = video.permute(1, 0, 2, 3).contiguous()   # back to (C, T, H, W)

    # Normalize each color channel separately at every pixel in every frame.
    # For a red value of 0.714, (0.714 - 0.485) / 0.229 is about 1.0.
    mean = IMAGENET_MEAN.to(device=video.device, dtype=video.dtype)
    std = IMAGENET_STD.to(device=video.device, dtype=video.dtype)
    video = (video - mean) / std

    # Add a batch of size 1. One RGB clip with 16 frames of 224 by 224 pixels
    # now has shape [1, 3, 16, 224, 224].
    return video.unsqueeze(0).to(device=device, dtype=dtype)   # (1, C, T, H, W)


# ============================================================================
# Encoding loop
# ============================================================================


def run_encoding(
    model,
    dataloader: DataLoader,
    output_dir: Path,
    num_frames: int,
    image_size: int,
    blocks_path: Optional[str],
    input_layout: str,
) -> None:
    """Run the encoder on each scene and save per-block activations."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Both helpers come from block_capture.py. A path like "encoder.layer"
    # selects model.encoder.layer directly. With no path, the helper tries
    # common names. Either way, these are the blocks inside model(video_input).
    if blocks_path:
        blocks = get_blocks_by_path(model, blocks_path)
        path_used = blocks_path
    else:
        blocks, path_used = find_transformer_blocks(model)
    logger.info(f"Hooking {len(blocks)} transformer blocks at `{path_used}`")

    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    n_total = len(dataloader.dataset)
    global_idx = 0

    # A batch groups several clips for loading. The inner loop below sends
    # one clip at a time to the encoder. Index b links it to its own metadata.
    for batch in dataloader:
        images = batch["images"]     # (B, C, T, H, W) in [0, 1]
        prompts = batch["prompts"]
        paths = batch["paths"]
        labels = batch["labels"]
        # PhyWorld-only: physics conditioning (None for IntPhys / InfLevel).
        init_conditions = batch.get("init_conditions")    # (B, 2) or None
        trajectories    = batch.get("trajectory")         # (B, 32, 2) or None
        # For example, "data/O1/scene7/clip2.mp4" becomes "O1_scene7_clip2".
        stems = ["_".join(Path(p).with_suffix("").parts[-3:]) for p in paths]

        for b, (stem, path, prompt, label) in enumerate(
            zip(stems, paths, prompts, labels.tolist())
        ):
            global_idx += 1
            job_dir = output_dir / stem
            # step_0000 gives the probe a familiar path. Here it always means the
            # single encoder pass. In Wan inversion, step_0000 and step_0050 can
            # hold different features for the same video at two noise levels.
            step_dir = job_dir / "step_0000"
            step_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"  [{global_idx}/{n_total}] encoding {stem}")

            video = preprocess_video(
                images[b], num_frames=num_frames, image_size=image_size,
                device=device, dtype=dtype,
            )   # (1, C, T, H, W)

            # B, C, T, H and W stand for batch, channels, time, height and width.
            # BTCHW moves the 16 frames before the 3 colors, giving [1, 16, 3, 224, 224].
            # The pixels stay the same. Only the order of the axes changes.
            if input_layout == "BTCHW":
                video_input = video.permute(0, 2, 1, 3, 4).contiguous()
            else:
                video_input = video

            # Entering "with" calls capture_forward_hooks from models/block_capture.py.
            # It registers a function that runs just after each block finishes.
            # It stores that block's hidden states in captured as a float32 tensor
            # on the CPU. The next block receives the original output. Leaving
            # "with" removes the hooks and keeps the data.
            with capture_forward_hooks(blocks) as captured:
                with torch.no_grad():
                    # This one call fills captured AND returns the encoder's final output.
                    # Only video_input goes into the model. no_grad skips gradient tracking.
                    outputs = model(video_input)

            # Check that every block ran before we assign a row to each result.
            if len(captured) != len(blocks):
                raise RuntimeError(
                    f"Captured {len(captured)}/{len(blocks)} blocks — model forward "
                    f"may not have reached every block. Check --input-layout "
                    f"(tried {input_layout}) and --blocks-path."
                )

            # Continue the small example from models/block_capture.py. Imagine two
            # blocks, four tokens and two features per token. Block 0 adds 1 to each
            # input value. Block 1 doubles the result. The second index selects video 0.
            #   Input tokens      [[0, 2], [4, 6], [8, 10], [12, 14]]
            #   captured[0][0]    [[1, 3], [5, 7], [9, 11], [13, 15]]
            #   captured[1][0]    [[2, 6], [10, 14], [18, 22], [26, 30]]
            # Each captured tensor has shape [1, 4, 2]. No tokens have been averaged yet.
            #
            # Append the model's official final output (last_hidden_state, after any
            # final layernorm/pooling-projection in the encoder). This is the
            # "encoded latent" you'd actually pass to a downstream task. In some HF
            # video encoders, last_hidden_state ≈ blocks[-1].output passed through one
            # additional layernorm — the difference is small but real.
            if hasattr(outputs, "last_hidden_state"):
                final = outputs.last_hidden_state
            elif isinstance(outputs, tuple):
                final = outputs[0]
            else:
                final = outputs
            # The two hooks filled keys 0 and 1. Key 2 holds the final output.
            # Suppose the tiny encoder returns block 1 unchanged. Then keys 1 and 2
            # contain equal values. A final normalization could make them different.
            captured[len(blocks)] = final.detach().float().cpu()

            # Each captured[i]: (1, seq, D)  →  stack to (num_blocks + 1, seq, D),
            # then mean-pool the seq dim with keepdim so the persisted file is
            # (num_blocks + 1, 1, D) — matches the diffusion pipelines.
            # squeeze(0) removes the one-video axis. sorted keeps the order 0, 1, 2.
            # Stacking three [4, 2] tensors gives [3, 4, 2]. All three must have the
            # same token count and feature size for this stack to work.
            feat = torch.stack([captured[i].squeeze(0) for i in sorted(captured)], dim=0)
            # Average the four tokens separately for each feature in each row.
            #   Block 0, feature 0 = (1 + 5 + 9 + 13) / 4 = 7
            #   Block 0, feature 1 = (3 + 7 + 11 + 15) / 4 = 9
            #   Block 1 doubled every value, so its mean is [14, 18].
            #   The final output in this example also gives [14, 18].
            # keepdim=True turns [3, 4, 2] into [3, 1, 2]. The file keeps one vector
            # per row. We can no longer tell which token had the value 13.
            feat = feat.mean(dim=1, keepdim=True).contiguous()

            # For these two blocks the encoder saves [3, 1, 2]. Wan inversion in
            # inference.py would save [2, 1, 2] at each chosen step if it captured
            # two blocks with two features each. Its writer saves only block outputs.
            # The separate VAE-only mode in inference.py saves latent tokens in one row.
            torch.save(feat, step_dir / "block_outputs.pt")

            # In our example num_transformer_blocks is 2, num_blocks is 3 and
            # final_output_index is 2. ProbeDataset averages the size-1 token axis
            # to get [3, 2]. In probe_pairwise.py, this gives three classifiers,
            # one for each block and one for the final output.
            meta = {
                "prompt": prompt, "label": label, "path": path,
                "image_size": image_size, "num_frames": num_frames,
                "encoder": "auto", "pool": "mean_all",
                "blocks_path": path_used,
                "num_blocks": feat.shape[0],
                "num_transformer_blocks": len(blocks),
                "final_output_index": feat.shape[0] - 1,
                "seq": feat.shape[1],
                "hidden_dim": feat.shape[2],
            }
            # For PhyWorld, keep the starting position, velocity and trajectory
            # with the clip so later analysis can match them to its features.
            if init_conditions is not None:
                meta["init_conditions"] = init_conditions[b].tolist()
            if trajectories is not None:
                meta["trajectory"] = trajectories[b].tolist()
            with open(job_dir / "meta.json", "w") as f:
                json.dump(meta, f, indent=2)

    logger.info(f"Encoding complete – {global_idx} sample(s)")


# ============================================================================
# Dataloader
# ============================================================================


def build_dataloader(
    data_dir: str, meta_csv: str,
    height: int, width: int, num_frames: int,
    dataset: str, batch_size: int, num_workers: int,
    phyworld_split: str = "00000",
) -> DataLoader:
    # PhyWorld reads an HDF5 file. IntPhys and InfLevel use a metadata CSV.
    # Each collate function groups samples into the batch used by run_encoding.
    if dataset == "phyworld":
        dataset_obj = PhyWorldParabolaDataset(
            h5_path=data_dir,
            split=phyworld_split,
            max_frames=None,
            image_size=None,
        )
        collate = partial(
            collate_phyworld,
            resolution_options=[(width, height)],
            frame_count_options=[num_frames],
        )
    elif dataset in DATASET_CLASSES:
        dataset_cls = DATASET_CLASSES[dataset]
        dataset_obj = dataset_cls(
            data_dir=data_dir,
            meta_path=meta_csv,
            skip_missing_files=True,
            resolution_options=[(width, height)],
            max_frames=None,
        )
        collate = partial(
            collate_intphys,
            resolution_options=[(width, height)],
            frame_count_options=[num_frames],
        )
    else:
        raise ValueError(
            f"Unknown dataset {dataset!r}; expected {list(DATASET_CLASSES)}"
        )
    return DataLoader(
        dataset_obj,
        batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=collate,
    )


# ============================================================================
# CLI
# ============================================================================


def parse_arguments():
    p = argparse.ArgumentParser(
        description="Per-block feature extraction from any HF video encoder.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--ckpt", type=str, required=True,
                   help="HuggingFace model id or local path (V-JEPA, VideoMAE, ...).")
    p.add_argument("--data-dir", type=str, required=True,
                   help="Dataset root, or for --dataset phyworld the path to "
                        "parabola_eval.hdf5.")
    p.add_argument("--dataset", type=str, default="inflevel", choices=list(DATASET_CLASSES))
    p.add_argument("--meta-csv", type=str, default=None,
                   help="Required for intphys / inflevel; ignored for phyworld.")
    p.add_argument("--phyworld-split", type=str, default="00000",
                   help="PhyWorld split: '00000' (1000 id), '00001' (56 ood), 'all'.")
    p.add_argument("--output-dir", type=Path, required=True)

    # Choose these settings for the checkpoint you loaded. For example,
    # 16 frames at 224 by 224 in BTCHW order give [1, 16, 3, 224, 224].
    # Model-specific input configuration — match the checkpoint's expected resolution/frames
    p.add_argument("--num-frames", type=int, default=16,
                   help="Frames fed to the encoder (V-JEPA 2: 64, VideoMAE v2: 16).")
    p.add_argument("--image-size", type=int, default=224,
                   help="Spatial size (V-JEPA 2: 256, VideoMAE v2: 224).")
    p.add_argument("--input-layout", type=str, default="BCTHW", choices=["BCTHW", "BTCHW"],
                   help="Model forward's expected tensor layout. V-JEPA 2: BCTHW. "
                        "VideoMAE: BTCHW.")
    p.add_argument("--blocks-path", type=str, default=None,
                   help="Explicit dotted path to the transformer block ModuleList "
                        "(e.g. 'encoder.layer'). Autodetected if omitted.")
    # NOTE: --pool was removed — features are always mean-pooled to
    # (num_blocks, 1, D) before saving, matching the diffusion pipelines.

    # Loader
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--num-workers", type=int, default=0)

    # Runtime
    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu",
                   choices=["cuda", "cpu"])
    p.add_argument("--dtype", type=str, default="float32",
                   choices=["float32", "bfloat16", "float16"])
    p.add_argument("--log-level", type=str, default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    return p.parse_args()


def main():
    args = parse_arguments()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)-8s %(name)s – %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Load the encoder, prepare the data loader, then extract and save features.
    # Training a probe is a separate step that reads the saved files.
    dtype = getattr(torch, args.dtype)
    model = load_encoder(args.ckpt, args.device, dtype=dtype)

    dataloader = build_dataloader(
        data_dir=args.data_dir,
        meta_csv=args.meta_csv if args.meta_csv is not None else "",
        height=args.image_size, width=args.image_size,
        num_frames=args.num_frames,
        dataset=args.dataset,
        batch_size=args.batch_size, num_workers=args.num_workers,
        phyworld_split=args.phyworld_split,
    )

    run_encoding(
        model=model,
        dataloader=dataloader,
        output_dir=args.output_dir,
        num_frames=args.num_frames,
        image_size=args.image_size,
        blocks_path=args.blocks_path,
        input_layout=args.input_layout,
    )


if __name__ == "__main__":
    main()
