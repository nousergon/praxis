import io
import json
from typing import Any

import pytest

import praxis.store
from praxis.store import S3, read_json, write


class _FakeClient:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def get_object(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"Body": io.BytesIO(self.body)}


class _RecordingClient:
    def __init__(self) -> None:
        self.put_calls: list[dict[str, Any]] = []

    def put_object(self, *args: Any, **kwargs: Any) -> None:
        self.put_calls.append(kwargs)


def test_read_json_rejects_malformed_body(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeClient(b'{"ok":true,"count":2}')

    def fail_import(name: str) -> None:
        raise AssertionError(f"import_module({name!r}) should not be called")

    with monkeypatch.context() as patch:
        patch.setattr(praxis.store.importlib, "import_module", fail_import)
        store = S3("test-region", client=fake)
        assert read_json(store, "s3://bucket/a/b") == {"ok": True, "count": 2}
        fake.body = b"{"
        with pytest.raises(json.JSONDecodeError):
            read_json(store, "s3://bucket/a/b")


def test_s3_write_sets_json_content_type(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _RecordingClient()

    def fail_import(name: str) -> None:
        raise AssertionError(f"import_module({name!r}) should not be called")

    with monkeypatch.context() as patch:
        patch.setattr(praxis.store.importlib, "import_module", fail_import)
        store = S3("test-region", client=fake)
        write(store, "s3://bucket/a/b", b'{"ok":true}')

    assert fake.put_calls == [
        {
            "Bucket": "bucket",
            "Key": "a/b",
            "Body": b'{"ok":true}',
            "ContentType": "application/json",
        }
    ]
