"""Prepare the bundled PRISM datasets without downloading or resplitting them."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parent
ARCHIVES = ROOT / "datasets"
DATASETS = ("baby", "sports", "clothing", "microlens")
BLOCK_SIZE = 1024 * 1024


def _verify(path: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(BLOCK_SIZE), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}. No existing files were overwritten.")


def prepare(dataset: str, data_root: Path) -> Path:
    """Verify existing inputs and unpack any missing files. Return the dataset folder."""
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset}")
    spec = json.loads((ARCHIVES / "manifest.json").read_text(encoding="utf-8"))[dataset]
    root = Path(data_root).expanduser().resolve()
    folder = root / dataset
    if folder.is_symlink() or folder.resolve() != folder:
        raise ValueError(f"Expected a local dataset folder at {folder}")
    folder.mkdir(parents=True, exist_ok=True)

    missing = []
    for name in (f"{dataset}.inter", "image_feat.npy", "text_feat.npy"):
        target = folder / name
        if target.is_symlink():
            raise ValueError(f"Refusing a symbolic link at {target}")
        if target.exists():
            _verify(target, spec["files"][name])
        else:
            missing.append(name)
    if not missing:
        return folder

    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        staging = Path(tmp)
        archive = staging / "inputs.zip"
        with archive.open("wb") as output:
            for index in range(1, spec["parts"] + 1):
                part = ARCHIVES / f"{dataset}.zip.{index:03d}"
                with part.open("rb") as source:
                    shutil.copyfileobj(source, output, BLOCK_SIZE)

        with ZipFile(archive) as bundle:
            for name in missing:
                path = staging / name
                with bundle.open(name) as source, path.open("wb") as output:
                    shutil.copyfileobj(source, output, BLOCK_SIZE)
                _verify(path, spec["files"][name])

        # Publish only verified files, without replacing a concurrent writer's output.
        for name in missing:
            path, target = staging / name, folder / name
            try:
                os.link(path, target)
            except FileExistsError:
                _verify(target, spec["files"][name])
            except OSError:
                # Some removable drives and network shares lack hard links.
                with path.open("rb") as source, target.open("xb") as output:
                    try:
                        shutil.copyfileobj(source, output, BLOCK_SIZE)
                        output.flush()
                    except OSError:
                        output.close()
                        target.unlink(missing_ok=True)
                        raise
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, help="Prepare one dataset (default: all).")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data", help="Output directory.")
    args = parser.parse_args()
    for dataset in (args.dataset,) if args.dataset else DATASETS:
        try:
            folder = prepare(dataset, args.data_root)
        except (OSError, ValueError, KeyError, BadZipFile) as error:
            parser.exit(1, f"{dataset}: {error}\n")
        print(f"{dataset} ready: {folder}")


if __name__ == "__main__":
    main()
