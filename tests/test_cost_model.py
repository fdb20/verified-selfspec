"""The cost model, refitted from the stored measurements, gives the report's numbers."""

from score_cost_model import load

from lckv import two_gpu_plan
from lckv.speedup_model import fit


def test_held_out_score_and_h100_constants():
    references, cells = load("references.csv"), load("cells.csv")
    models = fit(references, cells)
    h100 = models["H100"]
    assert round(h100.a, 2) == 4.00
    assert round(h100.s * 1e9, 3) == 0.370  # ms per GB: 2.7 TB/s
    held = [c for c in cells if not c["calibration"]]
    within = sum(
        abs(c["measured_ratio"] / models[c["gpu"]].predicted_speedup(c) - 1) <= 0.15 for c in held
    )
    assert (within, len(held)) == (73, 89)
    for c in cells:
        assert abs(models[c["gpu"]].predicted_speedup(c) - c["predicted_ratio_archive"]) < 1e-4


def test_planning_model_vericache_rows():
    rows = {row["scenario"]: row for row in two_gpu_plan.table()}
    key = "offloaded_spec_over_best_onchip_full"
    assert rows["one RTX, 32B, offloaded, VeriCache drafting, 64 GiB host"][key] == 1.303
    assert rows["one RTX, 32B, offloaded, VeriCache drafting, 128 GiB host"][key] == 1.839
    assert rows["two RTX, 70B, offloaded, VeriCache drafting"][key] == 1.64
