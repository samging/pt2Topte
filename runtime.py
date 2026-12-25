"""Run a .pte (with its optional .ptd) in ExecuTorch's Python runtime, on random inputs shaped from the program.

    .venv/bin/python runtime.py model.pte [model.ptd]
"""

import sys

import torch
from executorch.extension.pybindings.portable_lib import _load_for_executorch

DTYPES = {"Float": torch.float32, "Long": torch.int64, "Int": torch.int32, "Half": torch.float16}


def main() -> int:
    if len(sys.argv) not in (2, 3):
        print(__doc__, file=sys.stderr)
        return 2
    module = _load_for_executorch(sys.argv[1], data_path=sys.argv[2] if len(sys.argv) == 3 else None)
    meta = module.method_meta("forward")
    inputs = []
    for i in range(meta.num_inputs()):
        info = meta.input_tensor_meta(i)
        dtype = DTYPES.get(str(info.dtype()).split(".")[-1], torch.float32)
        inputs.append(torch.rand(tuple(info.sizes())).to(dtype))
        print(f"input {i}: {list(info.sizes())} {dtype}")
    for i, out in enumerate(module.forward(inputs)):
        print(f"output {i}: {list(out.shape)} {out.flatten()[:5].tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
