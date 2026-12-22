# SPDX-License-Identifier: Apache-2.0
"""Both release and offline ModelSlim checkpoints use the same 310P adapter."""

QWEN4_ARCHITECTURES = ("Qwen4MoeForConditionalGeneration", "Qwen4ExpForConditionalGeneration")


def qwen4_dflash2_taps(draft, target) -> tuple[int, ...]:
    """Resolve DFlash output IDs into MRv1 input taps, after HC mixing."""
    opts = getattr(draft, "dflash_config", None) or {}
    taps = tuple(getattr(draft, "eagle_aux_hidden_state_layer_ids", None) or ())
    ids = tuple(opts.get("target_layer_ids") or ())
    converted = tuple(i + 1 for i in ids)
    if taps and ids and taps != converted:
        raise ValueError("Qwen4 DFlash2 has conflicting input and output layer IDs")
    taps = taps or converted
    causal = getattr(draft, "is_causal", None)
    if causal is None:
        causal = opts.get("causal")
    specforge = draft.head_dim == 128
    depth = target.num_hidden_layers
    expected = (20, 24, 28, 32, 36) if specforge else (0, 3, 28, 35, 39)
    mask = opts.get("mask_token_id")
    if (
        "DFlash2DraftModel" not in (draft.architectures or ())
        or draft.head_dim not in (128, 256)
        or draft.hidden_size != 2048
        or draft.intermediate_size != 6144
        or draft.sliding_window != 2048
        or draft.num_hidden_layers != 5
        or draft.num_key_value_heads != 2
        or draft.num_attention_heads != 16
        or draft.vocab_size != target.vocab_size
        or list(draft.layer_types) != ["sliding_attention"] * 5
        or causal is not specforge
        or opts.get("sample_from_anchor", False)
        or not isinstance(mask, int)
        or not 0 <= mask < target.vocab_size
        or (opts.get("selector_top_k"), opts.get("selector_rank")) != (16, 256)
        or (opts.get("conv_kernel_size"), opts.get("conv_group_size")) != (2, 16)
    ):
        raise ValueError("Qwen4 310P expects RedHatAI (256, noncausal) or RadixArk/incoai (128, causal) DFlash2")
    if depth == 40:
        if taps != expected or mask != (248077 if specforge else 248044):
            raise ValueError(f"Unexpected Qwen4 DFlash2 mask or HC taps: mask={mask}, taps={taps}, expected={expected}")
    elif depth != 4 or taps != (0, 1, 2, 3):
        raise ValueError(f"Unsupported Qwen4 DFlash2 depth/taps: {depth}/{taps}")
    return taps
