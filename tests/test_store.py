"""Tests for the object-store reads in `praxis.store`."""

from __future__ import annotations

import io

import pytest

from praxis import store


class _FakeS3Client:
    """A truthy stand-in for a boto3 client that records keyword arguments."""

    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.calls: list[dict[str, str]] = []

    def get_object(self, **kwargs: str) -> dict[str, object]:
        self.calls.append(kwargs)
        return {"Body": io.BytesIO(self.payload)}


class _NoImport:
    """An `importlib` stand-in that fails if the SDK is imported at all."""

    @staticmethod
    def import_module(name: str) -> object:
        message = f"S3 must not import a module when a client is injected (asked for {name})"
        raise AssertionError(message)


def test_s3_read_preserves_object_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeS3Client(b"payload")

    with monkeypatch.context() as patch:
        patch.setattr(store, "importlib", _NoImport)
        data = store.S3("test-region", client=fake).read("s3://bucket/a/b")

    assert isinstance(data, bytes)
    assert data == b"payload"
    assert fake.calls == [{"Bucket": "bucket", "Key": "a/b"}]
