"""Run the target's linear layers and norms one token at a time during verification.

A verify call multiplies a (batch, width, features) block. The GEMM library may sum in a
different order for that shape than for the (batch, 1, features) block of a decode
step, which changes the last bit of some logits and, at a near-tie, the greedy token.
Splitting each call into ``width`` single-token calls gives the decode step's shapes.
"""

from contextlib import contextmanager


def _target_modules(model):
    modules = []
    for layer in model.layers:
        modules += [
            layer.attention_norm,
            layer.attention.wqkv,
            layer.attention.wo,
            layer.ffn_norm,
            layer.feed_forward.w1,
            layer.feed_forward.w3,
            layer.feed_forward.w2,
        ]
    modules += [model.norm, model.output]
    return list({id(module): module for module in modules}.values())


def _tokenwise(forward, width):
    import torch

    def tokenwise(x):
        with torch.inference_mode():
            outputs = [forward(x[:, t : t + 1].contiguous()).clone() for t in range(width)]
            return torch.cat(outputs, dim=1)

    return tokenwise


@contextmanager
def tokenwise_projections(engine, width):
    """Inside the block, every projection and norm runs once per query position."""
    modules = _target_modules(engine.model)
    previous = [vars(module).get("forward") for module in modules]
    for module in modules:
        module.forward = _tokenwise(module.forward, width)
    try:
        yield
    finally:
        for module, forward in zip(modules, previous):
            if forward is None:
                del module.forward
            else:
                module.forward = forward
