import json
import zipfile
import torch
import torch.nn as nn


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 5)

    def forward(self, x):
        return torch.relu(self.linear(x))


model = SimpleModel().eval()
example_inputs = (torch.randn(1, 10),)

exported_program = torch.export.export(model, example_inputs)

metadata = {
    "model_version": "1.2.0",
    "author": "ml-team",
    "labels": ["cat", "dog"],
    "input_dim_rank": [1,10],
}

output_path = "model.pt2"
metadata_json = json.dumps(metadata, indent=2)

# Save natively (writes under the model/ archive prefix)
torch.export.save(
    exported_program,
    output_path,
    extra_files={"metadata.json": metadata_json},
)

# Read back via torch.export.load
loaded_extra = {"metadata.json": ""}
torch.export.load(output_path, extra_files=loaded_extra)
print("Loaded via torch.export.load:", json.loads(loaded_extra["metadata.json"]))

# Read back via zipfile (resolving the archive prefix dynamically)
with zipfile.ZipFile(output_path, "r") as zf:
    print("Archive entries:", zf.namelist())
    meta_entry = next(name for name in zf.namelist() if name.endswith("metadata.json"))
    print("Loaded via zipfile:", json.loads(zf.read(meta_entry).decode("utf-8")))
