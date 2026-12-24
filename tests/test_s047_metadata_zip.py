"""ZIP format, corruption, raw-copy and fallback compatibility checks."""

from __future__ import annotations

import hashlib
import io
import json
import struct
import zipfile
import zlib
from pathlib import Path

import pytest

from emg_client.storage import metadata_zip as mz


def bundle(path: Path, variant: str = "normal") -> Path:
    class NonSeekable(io.BytesIO):
        def seek(self, *args):
            raise io.UnsupportedOperation

    data = NonSeekable() if variant == "descriptor" else io.BytesIO()
    with zipfile.ZipFile(data, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.comment = b"acquisition comment"
        for name in ("emg.csv", "emg_raw.csv", "events.csv", "quality.json"):
            info = zipfile.ZipInfo(name)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.comment = b"member comment"
            if variant == "extra":
                info.extra = struct.pack("<HH4s", 0xCAFE, 4, b"test")
            with archive.open(info, "w", force_zip64=variant == "zip64") as out:
                out.write(b"{}" if name == "quality.json" else b"0.001,1.2345,6.7890\n" * 6000)
        archive.writestr(
            "manifest.json",
            json.dumps(
                {
                    "session_id": "session",
                    "task": "free",
                    "mode": "discrete",
                    "files": [{"path": "emg.csv"}],
                }
            ),
        )
    path.write_bytes(data.getvalue())
    return path


def raw_members(path: Path) -> dict[str, bytes]:
    with path.open("rb") as source:
        layout, _, _ = mz._layout(source)
        return {m.name: _read_at(source, m.start, m.end - m.start) for m in layout}


def _read_at(stream, offset, size):
    stream.seek(offset)
    return stream.read(size)


@pytest.mark.parametrize("variant", ["normal", "zip64", "descriptor", "extra"])
def test_raw_members_and_standard_fallback(tmp_path: Path, variant: str) -> None:
    path = bundle(tmp_path / "bundle.zip", variant)
    original = path.read_bytes()
    candidate = mz.prepare_metadata_zip(
        path,
        {"notes": "new notes", "subject_id": "受试者"},
        expected_hash=hashlib.sha256(original).hexdigest(),
        crc_verified=False,
    )
    try:
        assert candidate.raw_copy == (variant == "normal")
        assert path.read_bytes() == original
        assert candidate.sha256 == hashlib.sha256(candidate.path.read_bytes()).hexdigest()
        with zipfile.ZipFile(path) as before, zipfile.ZipFile(candidate.path) as after:
            assert after.testzip() is None
            assert after.comment == before.comment
            assert set(before.namelist()) == set(after.namelist())
            for name in before.namelist():
                if name != "manifest.json":
                    assert before.read(name) == after.read(name)
                    assert before.getinfo(name).comment == after.getinfo(name).comment
            manifest = json.loads(after.read("manifest.json"))
            assert manifest["mode"] == "discrete"
            assert manifest["notes"] == "new notes"
            assert manifest["files"] == [{"path": "emg.csv"}]
        if candidate.raw_copy:
            before_raw, after_raw = raw_members(path), raw_members(candidate.path)
            for name in before_raw.keys() - {"manifest.json"}:
                assert before_raw[name] == after_raw[name]
    finally:
        candidate.path.unlink()


def test_verified_source_never_inflates_csv(tmp_path: Path, monkeypatch) -> None:
    path = bundle(tmp_path / "bundle.zip")
    original = zipfile.ZipFile.open

    def forbid_csv(self, name, *args, **kwargs):
        assert (name.filename if isinstance(name, zipfile.ZipInfo) else name) == "manifest.json"
        return original(self, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", forbid_csv)
    candidate = mz.prepare_metadata_zip(
        path, {"notes": "updated"}, expected_hash=mz.file_hash(path), crc_verified=True
    )
    candidate.path.unlink()


@pytest.mark.parametrize("damage", ["local_crc", "offset", "payload", "temporary"])
def test_corruption_never_replaces_the_original(tmp_path: Path, monkeypatch, damage: str) -> None:
    path = bundle(tmp_path / "bundle.zip")
    expected = mz.file_hash(path)
    content = bytearray(path.read_bytes())
    if damage == "local_crc":
        content[14] ^= 1
    elif damage == "offset":
        at = content.index(b"PK\x01\x02")
        struct.pack_into("<I", content, at + 42, 1)
    elif damage == "payload":
        content[40] ^= 1
    else:
        validate = mz.validate_candidate

        def corrupt(path, *args):
            with path.open("r+b") as stream:
                stream.seek(40)
                stream.write(b"BAD")
            return validate(path, *args)

        monkeypatch.setattr(mz, "validate_candidate", corrupt)
    path.write_bytes(content)
    with pytest.raises((OSError, zipfile.BadZipFile)):
        mz.prepare_metadata_zip(
            path, {"notes": "edited"}, expected_hash=expected, crc_verified=True
        )
    assert path.read_bytes() == content
    assert not list(tmp_path.glob("*.tmp"))


def test_unverified_crc_rejects_matching_hash_of_corrupt_payload(tmp_path: Path) -> None:
    path = bundle(tmp_path / "bundle.zip")
    with path.open("r+b") as stream:
        stream.seek(43)
        stream.write(b"bad compressed data")
    with pytest.raises((zipfile.BadZipFile, zlib.error)):
        mz.prepare_metadata_zip(path, {}, expected_hash=mz.file_hash(path), crc_verified=False)
    assert not list(tmp_path.glob("*.tmp"))
