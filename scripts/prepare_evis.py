"""Copy the official EVIS processor without its HDF5-only type import."""
import argparse
from pathlib import Path
import shutil


def prepare(source, output):
    relative = Path("dvs_gen/dvs/processor.py")
    original = (source / relative).read_text(encoding="utf-8")
    type_import = "from .recorder import GeneralDVSRecorder"
    if original.count(type_import) != 1 or "from __future__ import annotations" in original:
        raise ValueError("Unexpected EVIS processor import structure. Review compatibility patch.")
    # The original class uses this type only as an annotation. Our streaming
    # recorder supplies the same record(...) interface and writes NPZ.
    patched = original.replace(type_import, "from typing import TYPE_CHECKING\n\n"
                               "if TYPE_CHECKING:\n    from .recorder import GeneralDVSRecorder")
    docstring_end = patched.index('"""', patched.index('"""') + 3) + 3
    patched = patched[:docstring_end] + "\nfrom __future__ import annotations\n" + patched[docstring_end:]
    output.mkdir(parents=True, exist_ok=False)
    (output / relative).parent.mkdir(parents=True)
    (output / relative).write_text(patched, encoding="utf-8")
    shutil.copyfile(source / "LICENSE", output / "LICENSE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)
