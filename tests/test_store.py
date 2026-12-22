import io
import json
from typing import Any

import pytest

import praxis.store
from praxis.store import S3, keys, read_json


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


def test_s3_keys_keeps_later_page_after_empty_page(monkeypatch: pytest.MonkeyPatch) -> None:
    operations: list[str] = []
    paginate_calls: list[dict[str, str]] = []

    class FakePaginator:
        def paginate(self, **kwargs: str) -> Any:
            paginate_calls.append(kwargs)
            yield {}
            yield {"Contents": [{"Key": "p/z"}, {"Key": "p/a"}]}

    class FakeClient:
        def get_paginator(self, operation: str) -> Any:
            operations.append(operation)
            return FakePaginator()

    fake = FakeClient()

    def fail_import(name: str) -> None:
        raise AssertionError(f"import_module({name!r}) should not be called")

    with monkeypatch.context() as patch:
        patch.setattr(praxis.store.importlib, "import_module", fail_import)
        store = S3("test-region", client=fake)
        result = keys(store, "s3://bucket/p/")

    assert result == ["s3://bucket/p/a", "s3://bucket/p/z"]
    assert operations == ["list_objects_v2"]
    assert paginate_calls == [{"Bucket": "bucket", "Prefix": "p/"}]
