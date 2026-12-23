"""
Forward hooks that capture the output of every transformer block in a single
forward pass, used for the baseline encoders. The inversion loops use
``capture_block_outputs`` in ``wan_inversion.py``.
"""

# How can we see what each block passed to the next part of the model?
# This file finds the encoder's blocks and attaches a temporary forward hook
# to each selected block. A hook is a function PyTorch calls when a block
# finishes. It records the output features (hidden states) for later analysis.
#
# How this differs from wan_inversion.py
#   In encode_video_encoder.py, one video goes through the encoder once.
#   We look up block 0 with captured[0]. There is no inversion loop here.
#   In wan_inversion.py, the model runs at several noise levels. Its own
#   capture_block_outputs function groups results by step and block. For example,
#   outputs_out[5][0] holds block 0 at inversion step 5 during capture.
#   Both hooks read block outputs. Wan can also average patches at each time
#   point. The four-token example below shows what this changes.
#
from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, Iterable, Optional

import torch


@contextmanager
def capture_forward_hooks(
    blocks,
    block_indices: Optional[Iterable[int]] = None,
):
    """Context manager that hooks the given blocks and yields a dict ``{block_idx: output}``,
    filled as each block runs (float32, on CPU)."""
    # The caller uses this pattern in encode_video_encoder.py.
    #   with capture_forward_hooks(blocks) as captured:
    #       outputs = model(video_input)
    # The model returns its usual output. The hooks fill a separate dictionary
    # as the blocks run. At first the dictionary is empty.
    captured: Dict[int, torch.Tensor] = {}
    # Block numbers start at 0. None records all blocks. Passing [0, 2]
    # records only the first and third blocks. Block 1 still runs normally.
    selected = None if block_indices is None else set(block_indices)

    # Each call to make_hook remembers its own i. This is why the hook for
    # block 0 writes to captured[0] even after we finish the loop below.
    def make_hook(i: int):
        def hook(module, inp, out):
            # module is the block, inp holds its inputs, and out is its result.
            # If out is (hidden_states, extra_info), keep the first item. If out
            # is already a tensor, keep the full batch, including every video.
            hs = out[0] if isinstance(out, tuple) else out
            # Imagine a tiny model where block 0 adds 1 and block 1 doubles its input.
            # The shape [1, 4, 2] means one video, four tokens and two values per token.
            #   Input tokens      [[0, 2], [4, 6], [8, 10], [12, 14]]
            #   captured[0][0]    [[1, 3], [5, 7], [9, 11], [13, 15]]
            #   captured[1][0]    [[2, 6], [10, 14], [18, 22], [26, 30]]
            # The first index picks a block and the second picks a video.
            # For example, captured[1][0, 2] gives token 2 of video 0, or [18, 22].
            #
            # This hook keeps all four tokens. For comparison, suppose Wan groups
            # the same block 0 tokens into two time points with two patches each.
            # With temporal_pool=True, Wan averages patches within each time point.
            #   First time point   ([1, 3] + [5, 7]) / 2 = [3, 5]
            #   Second time point  ([9, 11] + [13, 15]) / 2 = [11, 13]
            # That gives shape [1, 2, 2]. With temporal_pool=False, Wan also keeps
            # the full [1, 4, 2] tensor here. Pooling for the saved file happens later.
            #
            # detach() stops gradient tracking for this stored value. float() uses
            # float32 and cpu() puts it in CPU memory. If block i runs twice while
            # the hook is active, the second result replaces the first.
            captured[i] = hs.detach().float().cpu()
        # The inner hook returns None, so PyTorch passes the original output on.
        # make_hook returns the function itself so we can register it below.
        return hook

    handles = []
    for i, block in enumerate(blocks):
        if selected is None or i in selected:
            # Registration tells PyTorch what to call later. Keep the handle
            # so we can remove this hook without touching other hooks.
            handles.append(block.register_forward_hook(make_hook(i)))

    try:
        # Pause here while the caller runs the model. The caller sees the same
        # dictionary that the hooks fill, so the results remain available afterward.
        yield captured
    finally:
        # Remove the hooks even if the model fails. This leaves captured intact.
        for h in handles:
            h.remove()
    #
    # After capture, encode_video_encoder.py adds the final encoder output
    # as entry 2 in our two-block example. It may include a final normalization.
    # It averages the tokens and saves a [3, 1, 2] tensor in
    # step_0000/block_outputs.pt.
    # Block 0's four tokens average to [7, 9]. The folder name step_0000 is just
    # a storage convention for this encoder. Wan's inference.py uses real inversion
    # step numbers and saves one pooled vector per captured block.


def find_transformer_blocks(model: torch.nn.Module):
    """Locate the list of transformer blocks in a Hugging Face encoder by trying the common
    attribute paths. Returns ``(blocks, path)``."""
    # Different encoders use different names for their block list. Return the
    # first path that exists and leads to a nonempty object with a length.
    candidates = [
        "encoder.layer",
        "encoder.layers",
        "encoder.blocks",
        "blocks",
        "transformer_blocks",          # CogVideoX, FLUX
        "vision_model.encoder.layers",
        "vjepa2.encoder.layer",
        "videomae.encoder.layer",
    ]
    for path in candidates:
        obj = model
        try:
            # For "encoder.layers", start at model, then visit model.encoder
            # and finally model.encoder.layers. Try the next path if a name is missing.
            for attr in path.split("."):
                obj = getattr(obj, attr)
        except AttributeError:
            continue
        if hasattr(obj, "__len__") and len(obj) > 0:
            return obj, path
    raise RuntimeError(
        f"Could not find transformer blocks. Tried: {candidates}.\n"
        f"Inspect `print(model)` and pass the correct path via --blocks-path."
    )


def get_blocks_by_path(model: torch.nn.Module, path: str):
    """Walk a dotted attribute path to return the target ModuleList."""
    # When the caller supplies --blocks-path, follow that exact path.
    # For example, "vision_model.encoder.layers" takes three attribute lookups.
    obj = model
    for attr in path.split("."):
        obj = getattr(obj, attr)
    return obj
