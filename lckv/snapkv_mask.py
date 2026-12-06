"""Corrected causal mask for MagicDec's SnapKV token selection (optional).

SnapKV scores each prompt token by the attention it gets from the last 32 prompt tokens
(the observation window). MagicDec repeats the KV heads to match the query heads and
flattens (head, time) before adding the causal mask, which puts the mask on the right
rows only when there are 4 query heads per KV head. Qwen2.5-7B has 7.

``fix_snapkv_mask`` recompiles ``Attention.gen_draft_kv`` with the one masking statement
replaced and binds it to every layer of an engine. All results in the report use
MagicDec's original mask; the fix is compared against it in the compressor study.
"""

import ast
import inspect
import textwrap
from types import MethodType

ORIGINAL = "attn_weights[:, :, -window_size:, -window_size:] += mask"
REPLACEMENT = (
    "attn_weights[:, :, :, -window_size:] += "
    "causal_window_mask(start_idx, end_idx, window_size, query_states)"
)


def causal_window_mask(start, end, window_size, query_states):
    """Mask for flattened (head, time) rows ``start:end``: row time is index % window."""
    import torch

    device = query_states.device
    times = torch.arange(start, end, device=device) % window_size
    keys = torch.arange(window_size, device=device)
    mask = torch.zeros((end - start, window_size), dtype=query_states.dtype, device=device)
    return mask.masked_fill(
        keys.unsqueeze(0) > times.unsqueeze(1), torch.finfo(query_states.dtype).min
    )


def corrected_selector(native):
    """Recompile MagicDec's ``gen_draft_kv`` with the masking statement replaced."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(native)))
    expected = ast.dump(ast.parse(ORIGINAL).body[0])
    matches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.AugAssign) and ast.dump(node) == expected
    ]
    if len(matches) != 1:
        raise ValueError("gen_draft_kv does not contain the expected masking statement")
    replacement = ast.parse(REPLACEMENT).body[0]
    matches[0].target, matches[0].value = replacement.target, replacement.value
    namespace = dict(native.__globals__, causal_window_mask=causal_window_mask)
    code = compile(ast.fix_missing_locations(tree), "<lckv.snapkv_mask>", "exec")
    exec(code, namespace)  # noqa: S102 -- MagicDec's own source with one statement replaced
    return namespace[native.__name__]


def fix_snapkv_mask(engine):
    """Use the corrected mask in every layer of a speculative engine."""
    layers = [layer.attention for layer in engine.model.layers]
    corrected = corrected_selector(type(layers[0]).gen_draft_kv)
    for attention in layers:
        attention.gen_draft_kv = MethodType(corrected, attention)
