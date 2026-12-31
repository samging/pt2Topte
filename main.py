"""Convert a torch.export ExportedProgram (.pt2) into an ExecuTorch program (.pte) and its weights (.ptd).

    .venv/bin/python main.py --input model.pt2 --output out/model.pte [--backend xnnpack|portable]
                             [--weights external|embedded] [--verify]

With --weights external (the default) the weights go to <output dir>/<output stem>.ptd and the .pte holds
only the program, so the runtime can memory-map the weights and a model update can replace either file.
The last line on stdout is a JSON summary, {"pte": ..., "ptd": [...], ...}, which the Kotlin API reads.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from executorch.exir import ExecutorchBackendConfig, to_edge_transform_and_lower
from torch.export.graph_signature import InputKind

BACKENDS = ("xnnpack", "portable")


def example_inputs(program: torch.export.ExportedProgram) -> tuple:
    """The inputs the program was exported with, or zeros shaped like its user inputs."""
    if program.example_inputs is not None:
        args, kwargs = program.example_inputs
        if not kwargs:
            return tuple(args)
    user_inputs = set(program.graph_signature.user_inputs)
    values = []
    for node in program.graph.nodes:
        if node.op == "placeholder" and node.name in user_inputs:
            fake = node.meta["val"]
            values.append(torch.zeros(tuple(int(d) for d in fake.shape), dtype=fake.dtype))
    return tuple(values)


def tag_delegate_weights(program: torch.export.ExportedProgram, inputs: tuple, tag: str):
    """Marks every weight for the .ptd file named `tag`, including the ones a delegate (XNNPACK) takes over.

    Weights that stay in the portable graph are moved out by ExecutorchBackendConfig(external_constants=...).
    Weights a delegate consumes are serialised by the delegate itself, which reads this tag from the unlifted
    graph's node metadata, so the program is unlifted, tagged and exported again.
    """
    from executorch.exir.passes.external_constants_pass import delegate_external_constants_pass_unlifted

    module = program.module()
    delegate_external_constants_pass_unlifted(module=module, gen_tag_fn=lambda _node: tag)
    exported = torch.export.export(module, inputs, strict=False)
    # The export loses the mark of a weight named as ONNX names them (MatMul_/model/q_proj.weight), which then stays in the .pte
    stored = {s.arg.name for s in exported.graph_signature.input_specs if s.kind != InputKind.USER_INPUT}
    for node in exported.graph.nodes:
        if node.op == "placeholder" and node.name in stored:
            node.meta.setdefault("custom", {})["delegate_constant_tag"] = tag
    return exported


def partitioners(backend: str) -> list:
    if backend == "xnnpack":
        from executorch.backends.xnnpack.partition.config import ALL_PARTITIONER_CONFIGS
        from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner

        return [XnnpackPartitioner(configs=[_within_rank(config) for config in ALL_PARTITIONER_CONFIGS])]
    return []


def _drop_shared_copies():
    """Takes out a copy of a tensor that is used itself too, before the graph is partitioned. XNNPACK takes it out of
    its part of the graph only then, and refuses that part: it gives the one tensor out twice. A reshape leaves such copies."""
    from executorch.backends.transforms.remove_clone_ops import RemoveCloneOpsTransform

    class DropSharedCopies(RemoveCloneOpsTransform):
        def _is_non_identity_clone(self, node) -> bool:
            # An answer of the program is a tensor of its own
            shared = len(node.args[0].users) > 1 and all(user.op != "output" for user in node.users)
            return not shared or super()._is_non_identity_clone(node)

    return DropSharedCopies(eliminate_quant_dequant_pairs=False)


def _tanh_gelu(program):
    """[program] with GELU's tanh form written out. XNNPACK has the exact form alone and takes this one for it, which is off by
    5e-4 at each: a Gemma of 18 layers then answers otherwise than its source."""
    gelu = torch.ops.aten.gelu.default

    def written_out(x, approximate="none"):
        if approximate != "tanh":
            return NotImplemented
        return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * (x * x * x))))

    used = any(n.target is gelu and n.kwargs.get("approximate", (n.args + ("none",))[1]) == "tanh" for n in program.graph.nodes)
    return program.run_decompositions({gelu: written_out}) if used else program


def _within_rank(config: type) -> type:
    """A partitioner config that leaves tensors of more dimensions than XNNPACK takes to ExecuTorch's own kernels.
    ExecuTorch's configs don't look, and a program with one lowers, then fails when it is loaded."""
    from executorch.backends.xnnpack.utils.xnnpack_constants import XNN_MAX_TENSOR_DIMS

    def fits(node) -> bool:
        value = node.meta.get("val")
        return all(v.dim() <= XNN_MAX_TENSOR_DIMS for v in (value if isinstance(value, (list, tuple)) else [value]) if isinstance(v, torch.Tensor))

    def get_partition(self, node, ep):
        nodes = config.get_partition(self, node, ep)
        return nodes if all(fits(n) and all(map(fits, n.all_input_nodes)) for n in nodes) else []

    return type(config.__name__, (config,), {"get_partition": get_partition})


def _no_weights() -> bytes:
    """A .ptd for an XNNPACK program with no weights: the runtime takes one with no .ptd for a program whose weights are
    missing, and refuses it. ExecuTorch refuses a .ptd with nothing in it, so this has one byte that no program asks for."""
    from executorch.exir._serialize.data_serializer import DataEntry, DataPayload
    from executorch.extension.flat_tensor.serialize.serialize import FlatTensorSerializer

    return bytes(FlatTensorSerializer().serialize(DataPayload(buffers=[b"\0"], named_data={"no_weights": DataEntry(0, 1, None)})))


def convert(input_path: Path, output_path: Path, backend: str = "xnnpack", external_weights: bool = True) -> dict:
    program = torch.export.load(str(input_path))
    inputs = example_inputs(program)
    tag = output_path.stem

    if backend != "portable":
        program = _tanh_gelu(program)
    if external_weights and backend != "portable":
        program = tag_delegate_weights(program, inputs, tag)

    edge = to_edge_transform_and_lower(program, transform_passes=[_drop_shared_copies()], partitioner=partitioners(backend))
    config = ExecutorchBackendConfig(external_constants=(lambda _node: tag) if external_weights else False)
    executorch_program = edge.to_executorch(config)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        executorch_program.write_to_file(f)

    ptd_files: list[str] = []
    if external_weights and executorch_program._tensor_data:
        executorch_program.write_tensor_data_to_file(str(output_path.parent))
        ptd_files = [str(output_path.parent / f"{name}.ptd") for name in executorch_program._tensor_data]
    elif external_weights and backend != "portable":
        ptd = output_path.with_name(f"{tag}.ptd")
        ptd.write_bytes(_no_weights())
        ptd_files = [str(ptd)]

    return {
        "pte": str(output_path),
        "ptd": ptd_files,
        "backend": backend,
        "inputs": [{"shape": list(t.shape), "dtype": str(t.dtype).removeprefix("torch.")} for t in inputs],
    }


def verify(result: dict, input_path: Path, atol: float = 1e-4) -> float:
    """Runs the .pte (with its .ptd) in ExecuTorch's Python runtime and compares it with the ExportedProgram."""
    from executorch.extension.pybindings.portable_lib import _load_for_executorch

    if len(result["ptd"]) > 1:
        raise RuntimeError("verify supports at most one .ptd file")
    program = torch.export.load(str(input_path))
    inputs = tuple(torch.rand(t.shape, dtype=t.dtype) if t.is_floating_point() else t for t in example_inputs(program))
    expected = program.module()(*inputs)
    expected = [expected] if isinstance(expected, torch.Tensor) else list(expected)

    module = _load_for_executorch(result["pte"], data_path=result["ptd"][0] if result["ptd"] else None)
    actual = module.forward(inputs)
    worst = 0.0
    for want, got in zip(expected, actual, strict=True):
        if want.shape != got.shape:
            raise RuntimeError(f"output shape {list(got.shape)} differs from {list(want.shape)}")
        worst = max(worst, (want - got).abs().max().item())
    if worst > atol:
        raise RuntimeError(f"ExecuTorch output differs from the ExportedProgram by {worst:.3e} (atol {atol:g})")
    return worst


def is_aoti_package(path: Path) -> bool:
    """An AOTInductor .pt2 holds compiled code (a *.wrapper.so or AOTI data) instead of a serialised graph."""
    import zipfile

    try:
        with zipfile.ZipFile(path) as zf:
            return any(name.endswith(".wrapper.so") or "/data/aotinductor/" in name for name in zf.namelist())
    except zipfile.BadZipFile:
        return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert a torch.export .pt2 into an ExecuTorch .pte (+ .ptd).")
    parser.add_argument("--input", type=Path, required=True, help="ExportedProgram .pt2 (torch.export.save)")
    parser.add_argument("--output", type=Path, required=True, help="the .pte to write; the .ptd goes next to it")
    parser.add_argument("--backend", choices=BACKENDS, default="xnnpack",
                        help="xnnpack: delegate supported ops to XNNPACK (default); portable: ExecuTorch kernels only")
    parser.add_argument("--weights", choices=("external", "embedded"), default="external",
                        help="external: weights in a .ptd next to the .pte (default); embedded: weights in the .pte")
    parser.add_argument("--verify", action="store_true",
                        help="run the result in ExecuTorch's Python runtime and compare with the ExportedProgram")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.input.is_file():
        print(f"no ExportedProgram at {args.input}", file=sys.stderr)
        return 2
    if is_aoti_package(args.input):
        print(f"{args.input} is an AOTInductor package (compiled for libtorch), not an ExportedProgram; "
              "convert the source again without --format aoti / --aoti", file=sys.stderr)
        return 2
    result = convert(args.input.resolve(), args.output.resolve(), args.backend, args.weights == "external")
    print(f"[OK]\twrote {result['pte']}" + "".join(f" + {p}" for p in result["ptd"]), file=sys.stderr)
    if args.verify:
        diff = verify(result, args.input.resolve())
        result["max_abs_diff"] = diff
        print(f"[OK]\tExecuTorch output matches the ExportedProgram (max abs diff {diff:.2e})", file=sys.stderr)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
