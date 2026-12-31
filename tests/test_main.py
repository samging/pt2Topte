"""convert(), run on ExecuTorch. Run with pt2Topte's environment."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main  # noqa: E402


class SevenDimensions(torch.nn.Module):
    """A convolution, then its answer in 7 dimensions, one more than XNNPACK takes, as Metric3D's upsampling has it"""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 12, 3, padding=1)

    def forward(self, x):
        y = self.conv(x).reshape(1, 1, 3, 2, 2, 4, 4).permute(0, 1, 5, 3, 6, 4, 2)
        return (y * 2).sum(1).reshape(1, 8, 8, 3) + 1


@pytest.mark.parametrize("backend", main.BACKENDS)
def test_more_dimensions_than_xnnpack_takes(tmp_path, backend):
    from executorch.extension.pybindings.portable_lib import _load_for_executorch

    model, x = SevenDimensions().eval(), torch.randn(1, 3, 4, 4)
    torch.export.save(torch.export.export(model, (x,)), tmp_path / "m.pt2")
    main.convert(tmp_path / "m.pt2", tmp_path / "m.pte", backend=backend)
    module = _load_for_executorch(str(tmp_path / "m.pte"), data_path=str(tmp_path / "m.ptd"))
    torch.testing.assert_close(module.forward((x,))[0], model(x), atol=1e-5, rtol=1e-5)
    # XNNPACK still has what it takes
    assert (b"XnnpackBackend" in (tmp_path / "m.pte").read_bytes()) == (backend == "xnnpack")


class SharedCopy(torch.nn.Module):
    def forward(self, x):
        y = x * 2 + 1
        return torch.cumsum(y, 1) + torch.cumsum(y.clone(), 2), y.clone()


@pytest.mark.parametrize("backend", main.BACKENDS)
def test_a_copy_of_a_tensor_used_itself(tmp_path, backend):
    from executorch.extension.pybindings.portable_lib import _load_for_executorch

    model, x = SharedCopy(), torch.randn(1, 4, 8)
    torch.export.save(torch.export.export(model, (x,)), tmp_path / "m.pt2")
    made = main.convert(tmp_path / "m.pt2", tmp_path / "m.pte", backend=backend)
    module = _load_for_executorch(made["pte"], data_path=made["ptd"][0] if made["ptd"] else None)
    for got, want in zip(module.forward((x,)), model(x), strict=True):
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


class NoWeights(torch.nn.Module):
    def forward(self, x):
        return torch.softmax(x, -1)


def test_a_model_without_weights_has_a_ptd_that_loads(tmp_path):
    from executorch.extension.pybindings.portable_lib import _load_for_executorch

    x = torch.randn(1, 10)
    torch.export.save(torch.export.export(NoWeights(), (x,)), tmp_path / "m.pt2")
    made = main.convert(tmp_path / "m.pt2", tmp_path / "m.pte")
    assert made["ptd"] == [str(tmp_path / "m.ptd")]
    module = _load_for_executorch(made["pte"], data_path=made["ptd"][0])
    torch.testing.assert_close(module.forward((x,))[0], NoWeights()(x), atol=1e-5, rtol=1e-5)
    assert main.convert(tmp_path / "m.pt2", tmp_path / "p.pte", backend="portable")["ptd"] == []


def run(monkeypatch, module, *args) -> int:
    monkeypatch.setattr(sys, "argv", ["x", *map(str, args)])
    return module.main()


@pytest.mark.parametrize("weights", ["external", "embedded"])
def test_the_command_line(tmp_path, monkeypatch, capfd, weights):
    import json
    import runtime
    from helper.read import ret_met

    program, pte = tmp_path / "m.pt2", tmp_path / "m.pte"
    torch.export.save(torch.export.export(SevenDimensions().eval(), (torch.randn(1, 3, 4, 4),)), program, extra_files={"metadata.json": '{"labels": ["cat"]}'})
    assert ret_met(program) == {"labels": ["cat"]}
    assert run(monkeypatch, main, "--input", program, "--output", pte, "--weights", weights, "--verify") == 0
    result = json.loads(capfd.readouterr().out.strip().splitlines()[-1])
    assert result["max_abs_diff"] < 1e-4 and len(result["ptd"]) == (weights == "external")
    assert run(monkeypatch, runtime, pte, *result["ptd"]) == 0
    assert "output 0: [1, 8, 8, 3]" in capfd.readouterr().out


def test_what_is_no_program_is_refused(tmp_path, monkeypatch, capfd):
    import zipfile

    assert run(monkeypatch, main, "--input", tmp_path / "no.pt2", "--output", tmp_path / "m.pte") == 2
    with zipfile.ZipFile(tmp_path / "aoti.pt2", "w") as zf:
        zf.writestr("m/data/aotinductor/model/x.wrapper.so", b"")
    assert run(monkeypatch, main, "--input", tmp_path / "aoti.pt2", "--output", tmp_path / "m.pte") == 2
    assert "AOTInductor" in capfd.readouterr().err
    assert not (tmp_path / "m.pte").exists()


def test_weights_named_as_onnx_names_them_are_in_the_ptd(tmp_path):
    class Named(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.add_module("MatMul_/model/q_proj/output_0", torch.nn.Linear(64, 64, bias=False))

        def forward(self, x):
            return getattr(self, "MatMul_/model/q_proj/output_0")(x)

    torch.export.save(torch.export.export(Named().eval(), (torch.randn(1, 4, 64),)), tmp_path / "m.pt2")
    main.convert(tmp_path / "m.pt2", tmp_path / "m.pte")
    size = 64 * 64 * 4
    assert (tmp_path / "m.pte").stat().st_size < size <= (tmp_path / "m.ptd").stat().st_size


@pytest.mark.parametrize("approximate", ["tanh", "none"])
def test_both_forms_of_gelu(tmp_path, approximate):
    from executorch.extension.pybindings.portable_lib import _load_for_executorch

    class Gelu(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.gelu(x, approximate=approximate)

    x = torch.linspace(-6, 6, 4001)[None]
    torch.export.save(torch.export.export(Gelu(), (x,)), tmp_path / "m.pt2")
    made = main.convert(tmp_path / "m.pt2", tmp_path / "m.pte")
    module = _load_for_executorch(made["pte"], data_path=made["ptd"][0])
    torch.testing.assert_close(module.forward((x,))[0], Gelu()(x), atol=3e-6, rtol=1e-6)
    assert b"XnnpackBackend" in (tmp_path / "m.pte").read_bytes()
