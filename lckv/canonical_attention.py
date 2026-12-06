"""Target attention one query position at a time during verification.

MagicDec verifies all ``width`` drafted positions of a request in one causal FlashInfer
call. Here each position gets its own single-query plan over exactly the KV it may see,
which is the call a decode step makes. FlashInfer picks how to split a long KV from all
requests' lengths, so a result can still differ in the last bit from a decode step taken
when the other requests had other lengths.
The plans depend only on the page tables, so they are built once per verify call, at
the first layer, and reused by every later layer.
"""

from contextlib import contextmanager

WORKSPACE_BYTES = 128 * 1024 * 1024


def _wrapper(engine):
    import flashinfer
    import torch

    def int32(values):
        return values.to(dtype=torch.int32, device=engine.device)

    batch = engine.batch_size
    return flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        torch.empty(WORKSPACE_BYTES, dtype=torch.uint8, device=engine.device),
        "NHD",
        use_cuda_graph=True,
        qo_indptr_buf=int32(torch.arange(batch + 1)),
        paged_kv_indptr_buf=int32(torch.zeros(batch + 1)),
        paged_kv_indices_buf=int32(torch.zeros(engine.max_num_pages)),
        paged_kv_last_page_len_buf=int32(torch.ones(batch)),
    )


def _plan_positions(engine, width, wrappers):
    import torch

    config, page, batch = engine.model.config, engine.page_size, engine.batch_size
    indptr = engine.paged_kv_indptr.tolist()
    indices = engine.paged_kv_indices.clone()
    last = engine.paged_kv_last_page_len.tolist()
    totals = [(indptr[r + 1] - indptr[r] - 1) * page + last[r] for r in range(batch)]
    for position, wrapper in enumerate(wrappers):
        visible = [n - width + 1 + position for n in totals]
        counts = [(n - 1) // page + 1 for n in visible]
        pointers = [0]
        for count in counts:
            pointers.append(pointers[-1] + count)
        wrapper.plan(
            qo_indptr=torch.arange(batch + 1, dtype=torch.int32, device=indices.device),
            paged_kv_indptr=engine.paged_kv_indptr.new_tensor(pointers),
            paged_kv_indices=torch.cat(
                [indices[indptr[r] : indptr[r] + count] for r, count in enumerate(counts)]
            ),
            paged_kv_last_page_len=engine.paged_kv_last_page_len.new_tensor(
                [(n - 1) % page + 1 for n in visible]
            ),
            num_qo_heads=config.n_head,
            num_kv_heads=config.n_local_heads,
            head_dim=config.head_dim,
            page_size=page,
            q_data_type=engine.dtype,
            causal=True,
        )


@contextmanager
def per_query_attention(engine, width):
    """Inside the block, target attention runs one single-query call per position."""
    import torch

    config, batch = engine.model.config, engine.batch_size
    pool = vars(engine).setdefault("per_query_wrappers", [])
    while len(pool) < width:
        pool.append(_wrapper(engine))
    wrappers = pool[:width]
    planned = False

    def attention(q, kv_cache):
        nonlocal planned
        if not planned:
            # The page tables hold this round's lengths only once pre_verify has run,
            # which is after this context is entered and before the first layer.
            _plan_positions(engine, width, wrappers)
            planned = True
        queries = q.reshape(batch, width, config.n_head, config.head_dim)
        with torch.inference_mode():
            outputs = [
                wrapper.run(queries[:, position].contiguous(), kv_cache).clone()
                for position, wrapper in enumerate(wrappers)
            ]
        return torch.stack(outputs, dim=1).reshape(batch * width, config.n_head, config.head_dim)

    layers = [layer.attention for layer in engine.model.layers]
    native = [layer.attn_decode for layer in layers]
    for layer in layers:
        layer.attn_decode = attention
    try:
        yield
    finally:
        for layer, kernel in zip(layers, native):
            layer.attn_decode = kernel
