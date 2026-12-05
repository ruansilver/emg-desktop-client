"""Create the Apple Silicon source build kit from a committed revision."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import tarfile
import tomllib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    model = args.model.read_bytes()
    if hashlib.sha256(model).hexdigest() != MODEL_SHA256:
        parser.error("Model checksum mismatch")
    root = Path(__file__).resolve().parent.parent
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    packed = subprocess.check_output(["git", "archive", "--format=tar", revision], cwd=root)
    payload = {}
    with tarfile.open(fileobj=io.BytesIO(packed)) as source:
        for entry in source:
            if entry.isfile():
                payload[entry.name] = (source.extractfile(entry).read(), entry.mode)
    version = tomllib.loads(payload["pyproject.toml"][0].decode("utf-8"))["project"]["version"]
    payload["assets/hand_landmarker.task"] = (model, 0o644)
    payload["SOURCE_COMMIT"] = ((revision + "\n").encode(), 0o644)
    payload["BUILD-MAC.command"] = (
        b'#!/bin/bash\nset -euo pipefail\ncd "$(dirname "$0")"\n'
        b'exec bash packaging/build_macos.command\n', 0o755,
    )
    info = {
        "version": version, "source_commit": revision, "target": "macos-arm64",
        "kind": "source_build_kit", "model_sha256": MODEL_SHA256,
        "native_app_built": False, "target_runtime_verified": False,
        "entrypoint": "BUILD-MAC.command", "instructions": "packaging/README-native.md",
    }
    payload["build-info.json"] = ((json.dumps(info, indent=2) + "\n").encode(), 0o644)
    payload["SHA256SUMS"] = ("".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n"
        for name, (data, _) in sorted(payload.items())
    ).encode(), 0o644)
    output = (args.output or Path(f"dist/release-{version}")).resolve()
    output.mkdir(parents=True, exist_ok=True)
    name = f"emg-desktop-client-{version}-macos-arm64-build-kit"
    archive = output / (name + ".zip")
    with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=6) as bundle:
        for path, (data, mode) in sorted(payload.items()):
            entry = ZipInfo(name + "/" + path)
            entry.create_system = 3
            entry.external_attr = (0o100000 | mode) << 16
            entry.compress_type = ZIP_DEFLATED
            bundle.writestr(entry, data)
    with archive.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    archive.with_suffix(".zip.sha256").write_text(
        f"{checksum}  {archive.name}\n", encoding="utf-8",
    )
    print(archive)
    print(checksum)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
