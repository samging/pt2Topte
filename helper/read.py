import json
from pathlib import Path
import zipfile

def ret_met():
    pt2_path = Path(__file__).with_name("model.pt2")

    with zipfile.ZipFile(pt2_path, "r") as zf:
        meta_entry = next(name for name in zf.namelist() if name.endswith("metadata.json"))
        metadata = json.loads(zf.read(meta_entry).decode("utf-8"))
        return metadata

if __name__ == "__main__": ...
