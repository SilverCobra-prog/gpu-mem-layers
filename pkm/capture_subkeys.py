"""Capture layer 2 before final PKM selection for the pkm_prefetch benchmark.

Pass a loaded Sakana fwpkm-l12-fa-pkm2_6_10 model and 5,120 token IDs.
Run in eval mode on CPU with float32 parameters to reproduce the reference.
"""

from pathlib import Path

import torch


class _Captured(Exception):
    pass


@torch.inference_mode()
def capture_subkeys(model, token_ids, path):
    memory = model.model.layers[2].pkm
    if model.training or len(token_ids) < 5120:
        raise ValueError("Expected an evaluation model and at least 5,120 tokens")
    if memory.keys.shape.numel() != 4 * 2 * 512 * 256 or memory.knn != 32:
        raise ValueError("Expected four heads with 512 subkeys per half and top-k 32")
    original = memory.get_indices
    records = []

    def capture(query, k):
        q = query.view(256, 4, 512)
        keys = memory.keys.view(4, 2, 512, 256)
        left, left_id = torch.einsum("blh,lkh->blk", q[:, :, :256], keys[:, 0]).topk(k)
        right, right_id = torch.einsum("blh,lkh->blk", q[:, :, 256:], keys[:, 1]).topk(k)
        scores, ids = original(query, k)
        records.append((left, right, left_id.int(), right_id.int(), ids.int(), scores))
        raise _Captured

    # Stop after the first PKM router. Later layers cannot affect its inputs.
    memory.get_indices = capture
    try:
        for start in range(0, 5120, 256):
            tokens = torch.as_tensor(token_ids[start:start + 256], device=memory.keys.device)
            try:
                model(input_ids=tokens[None], use_cache=False, no_compile=True)
            except _Captured:
                continue
            raise RuntimeError("The model did not call the layer-2 router")
    finally:
        memory.get_indices = original

    with Path(path).open("xb") as output:
        for record in records:
            for tensor in record:
                dtype = "<f4" if tensor.is_floating_point() else "<i4"
                output.write(tensor.cpu().numpy().astype(dtype, copy=False).tobytes())
