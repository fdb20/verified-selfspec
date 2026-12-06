"""The cost model of the report's methodology section: when does self-speculation pay?

On a memory-bound GPU, with W the weight bytes, k the KV bytes per token, B the batch,
S the context and K the draft budget:

    t_full   = a   + s (W + B S k)
    t_draft  = a_d + s (W + B (K + 64) k)       64: the draft cache's recent window
    t_verify = t_full (1 + q gamma)
    t_round  = gamma t_draft + t_verify + h

A round that commits tau tokens per request is a speedup of
tau (t_full + h_step) / t_round  ~  tau / (1 + gamma c),  c = t_draft / t_full.

``fit`` finds a and s per GPU from every full-KV reference (which hold no speculative
information), and a_d, q and h from that GPU's calibration configurations only.
``predicted_speedup`` then predicts each configuration's measured decode speedup from its
measured round count, so it tests the cost of a round, not acceptance.
"""

from __future__ import annotations

from dataclasses import dataclass

DRAFT_WINDOW = 64
# Weight bytes and KV bytes per token (BF16) of the models the project ran.
MODELS = {
    "7B": (15_231_233_024, 57_344),  # Qwen2.5-7B and Qwen2.5-7B-Instruct-1M
    "14B": (29_540_067_328, 196_608),  # Qwen2.5-14B
}


def model_bytes(model):
    return MODELS["14B" if "14B" in model else "7B"]


def step_bytes(model, batch, tokens):
    weights, per_token = model_bytes(model)
    return weights + batch * tokens * per_token


@dataclass(frozen=True)
class CostModel:
    a: float  # ms per full-KV step, fixed part
    s: float  # ms per byte read
    a_d: float  # ms per draft call, fixed part
    q: float  # extra verify cost per drafted position, as a share of a full step
    h_round: float  # host ms per speculative round
    h_step: float  # host ms per full-KV step

    def full_ms(self, model, batch, context):
        return self.a + self.s * step_bytes(model, batch, context)

    def draft_ms(self, model, batch, budget):
        return self.a_d + self.s * step_bytes(model, batch, budget + DRAFT_WINDOW)

    def round_ms(self, model, batch, context, budget, gamma):
        full = self.full_ms(model, batch, context)
        verify = full * (1 + self.q * gamma)
        return gamma * self.draft_ms(model, batch, budget) + verify + self.h_round

    def predicted_speedup(self, cell):
        """Full-KV decode time over speculative decode time, at the measured round counts."""
        model, batch, context = cell["model"], cell["batch"], cell["context"]
        full = self.full_ms(model, batch, context) + self.h_step
        spec = self.round_ms(model, batch, context, cell["budget"], cell["gamma"])
        return cell["full_rounds"] * full / (cell["rounds"] * spec)


def _line(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - slope * mx, slope


def fit(references, cells):
    """One ``CostModel`` per GPU that has calibration cells.

    ``references``: full-KV runs with ``gpu, model, context, batch, full_ms, full_host_ms``.
    ``cells``: speculative runs with ``gpu, model, context, batch, gamma, budget, draft_ms,
    verify_ms, host_ms, full_ms`` (their reference's step) and ``calibration`` (0 or 1).
    """
    models = {}
    for gpu in sorted({c["gpu"] for c in cells if c["calibration"]}):
        refs = [r for r in references if r["gpu"] == gpu]
        a, s = _line(
            [step_bytes(r["model"], r["batch"], r["context"]) for r in refs],
            [r["full_ms"] for r in refs],
        )
        cal = [c for c in cells if c["gpu"] == gpu and c["calibration"]]
        a_d = sum(
            c["draft_ms"] - s * step_bytes(c["model"], c["batch"], c["budget"] + DRAFT_WINDOW)
            for c in cal
        ) / len(cal)
        q = sum(c["gamma"] * (c["verify_ms"] / c["full_ms"] - 1) for c in cal) / sum(
            c["gamma"] ** 2 for c in cal
        )
        models[gpu] = CostModel(
            a=a,
            s=s,
            a_d=a_d,
            q=q,
            h_round=sum(c["host_ms"] for c in cal) / len(cal),
            h_step=sum(r["full_host_ms"] for r in refs) / len(refs),
        )
    return models


def speedup(tau, gamma, c):
    """The approximate speedup tau / (1 + gamma c)."""
    return tau / (1 + gamma * c)


def tokens_per_round(acceptance, gamma):
    """Expected tokens per round if each draft is accepted independently."""
    if acceptance == 1:
        return gamma + 1
    return (1 - acceptance ** (gamma + 1)) / (1 - acceptance)
