import torch
from executorch.exir import to_edge
from helper.read import ret_met
from executorch.runtime import Runtime

exported_program = torch.export.load("model.pt2")
edge_program = to_edge(exported_program)
executorch_program = edge_program.to_executorch()

with open("model.pte", "wb") as f:
    f.write(executorch_program.buffer)

valz = ret_met()
et_runtime = Runtime.get()
program = et_runtime.load_program("model.pte")

meta_dimz = valz['input_dim_rank']
input_tensor = torch.randn(meta_dimz)
print(input_tensor)
forward = program.load_method("forward")
outputs = forward.execute([input_tensor])
