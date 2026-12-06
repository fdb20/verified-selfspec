"""Run the benchmark scripts on the CPU engine (``tests/test_scripts.py``).

Python imports this at start-up in every process that has this directory on its path,
including the processes the scripts spawn for their engines.
"""

import os
import sys

if os.environ.get("LCKV_CPU_ENGINE"):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import magicdec_cpu
    import torch

    import lckv.engine

    sys.modules["flashinfer"] = magicdec_cpu.fake_flashinfer()
    torch.cuda.synchronize = lambda *args, **kwargs: None
    torch.cuda.get_device_name = lambda *args, **kwargs: "cpu"

    def load_engine(checkpoint_dir, *, batch_size, max_length, draft_budget=None, **_):
        with open(os.environ["LCKV_CPU_ENGINE"], "a") as log:
            log.write(f"{os.getpid()}\n")
        return magicdec_cpu.make_engine(
            spec=draft_budget is not None,
            batch=batch_size,
            capacity=max_length,
            budget=draft_budget or 0,
        )

    lckv.engine.load_engine = load_engine
    lckv.engine.cuda_memory = lambda torch: {}
