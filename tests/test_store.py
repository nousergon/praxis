import pytest

from praxis.store import split


def test_split_rejects_malformed_locations() -> None:
    assert split("s3://bucket/a/b") == ("bucket", "a/b")
    for url in ("s3://bucket", "s3:///key", "bucket/key"):
        with pytest.raises(ValueError):
            split(url)
