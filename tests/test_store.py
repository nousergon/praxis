import io
import json
from typing import Any

import pytest

import praxis.store
from praxis.store import S3, read_json, split


class _FakeClient:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def get_object(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"Body": io.BytesIO(self.body)}


def test_split_rejects_malformed_locations() -> None:
    assert split("s3://bucket/a/b") == ("bucket", "a/b")
    for url in ("s3://bucket", "s3:///key", "bucket/key"):
        with pytest.raises(ValueError):
            split(url)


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


def test_s3_read_preserves_object_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    class _FakeClient:
        def __bool__(self) -> bool:
            return True

        def get_object(self, **kwargs: Any) -> dict[str, Any]:
            calls.append(kwargs)
            return {"Body": io.BytesIO(b"payload")}

    def fail_import(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"import_module{args!r} should not be called")

    with monkeypatch.context() as patch:
        patch.setattr(praxis.store.importlib, "import_module", fail_import)
        store = S3("test-region", client=_FakeClient())
        payload = store.read("s3://bucket/a/b")

    assert isinstance(payload, bytes)
    assert payload == b"payload"
    assert calls == [{"Bucket": "bucket", "Key": "a/b"}]


def test_s3_write_sets_json_content_type(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    class _FakeClient:
        def __bool__(self) -> bool:
            return True

        def put_object(self, **kwargs: Any) -> dict[str, Any]:
            calls.append(kwargs)
            return {}

    def fail_import(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"import_module{args!r} should not be called")

    with monkeypatch.context() as patch:
        patch.setattr(praxis.store.importlib, "import_module", fail_import)
        store = S3("test-region", client=_FakeClient())
        store.write("s3://bucket/a/b", b'{"ok":true}')

    assert calls == [
        {
            "Bucket": "bucket",
            "Key": "a/b",
            "Body": b'{"ok":true}',
            "ContentType": "application/json",
        }
    ]


def test_s3_keys_keeps_later_page_after_empty_page(monkeypatch: pytest.MonkeyPatch) -> None:
    operations: list[str] = []
    paginate_args: list[dict[str, Any]] = []

    class _FakePaginator:
        def paginate(self, **kwargs: Any) -> Any:
            paginate_args.append(kwargs)
            yield {}
            yield {"Contents": [{"Key": "p/z"}, {"Key": "p/a"}]}

    class _FakeClient:
        def get_paginator(self, operation: str) -> _FakePaginator:
            operations.append(operation)
            return _FakePaginator()

    def fail_import(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"import_module{args!r} should not be called")

    with monkeypatch.context() as patch:
        patch.setattr(praxis.store.importlib, "import_module", fail_import)
        store = S3("test-region", client=_FakeClient())
        assert store.keys("s3://bucket/p/") == ["s3://bucket/p/a", "s3://bucket/p/z"]

    assert operations == ["list_objects_v2"]
    assert paginate_args == [{"Bucket": "bucket", "Prefix": "p/"}]
