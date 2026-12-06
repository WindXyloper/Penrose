import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.dirname(os.path.dirname(__file__))))

from penrose_v2.wavepacket_layer import TorusWavepacketLayer
from tests.stage7 import _s7_eval, _s7_machine, _s7_task_order


class _ModularField:
    """把 int8 步长量化交给引擎的模 256 加法（`field_step` 的 ±127 截断破坏 Z_256 群结构）。"""

    def __init__(self, layer: TorusWavepacketLayer) -> None:
        self.layer = layer

    def field_step(self, h, quantize_v: bool = True, eta=None):
        return self.layer.field_step(h, quantize_v=False, eta=eta)


payload = torch.load("workspace/_layer_t1.pt", map_location="cpu", weights_only=True)
layer = TorusWavepacketLayer.from_dict(payload, device="cpu")
task = _s7_task_order()
rows = task["rows"]
for name, backend in (("raw(clamp)", layer), ("modular", _ModularField(layer))):
    machine = _s7_machine(backend, 3, task["out_syms"])  # type: ignore[arg-type]
    ev = _s7_eval(machine, rows)
    print(
        name,
        "exact", ev["exact"], "/", ev["total"],
        "slot", ev["slot_accuracy"],
        "frames", ev["frames_ok"],
        "idle0", ev["idle_wfi_zero_drift"],
    )
    print("  ", [(rec["got"], rec["want"], rec["ticks"]) for rec in ev["records"]])




