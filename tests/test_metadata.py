import pytest
from core.model_metadata import extract_metadata


def test_extract_metadata_file(tmp_path):
    p = tmp_path / "model.safetensors"
    p.write_bytes(b"hello")
    meta = extract_metadata(p)
    assert meta.sha256
    assert meta.file_size_bytes == 5
    assert meta.model_name == "model.safetensors"
