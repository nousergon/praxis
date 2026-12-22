import io
import json
from typing import Any

import pytest

import praxis.store
from praxis.store import S3, read_json


class _FakeClient:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def get_object(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"Body": io.BytesIO(self.body)}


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
