import json
import zipfile
from pathlib import Path


def ret_met(pt2_path: str | Path | None = None, name: str = "metadata.json") -> dict:
    """Reads a JSON file stored in a .pt2 archive (torch.export.save extra_files), wherever its prefix puts it."""
    pt2_path = Path(pt2_path) if pt2_path else Path(__file__).with_name("model.pt2")
    with zipfile.ZipFile(pt2_path, "r") as zf:
        meta_entry = next(entry for entry in zf.namelist() if entry.endswith(name))
        return json.loads(zf.read(meta_entry).decode("utf-8"))


if __name__ == "__main__":
    import sys

    print(ret_met(sys.argv[1] if len(sys.argv) > 1 else None))
