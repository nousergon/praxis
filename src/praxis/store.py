"""Operator-named S3 objects (`s3://bucket/key`): reading or replacing one object and listing a prefix;
and reading an operator-named SSM parameter (a secret's name, never its value, is configured).

The host's budget step and alert intake read evidence other producers publish; the operator's
configuration names where (`records.Signals`), so no bucket or key lives in this package. boto3 is
the operator's (the `host` extra) and is imported only when a store is first used.
"""
from __future__ import annotations

import importlib
import json
from typing import Any, Protocol


class Store(Protocol):
    """Read access to operator-named objects."""

    def read(self, url: str) -> bytes: ...

    def keys(self, prefix: str) -> list[str]: ...


def split(url: str) -> tuple[str, str]:
    """`s3://bucket/key` as (bucket, key); anything else is refused."""
    bucket, sep, key = url.removeprefix("s3://").partition("/")
    if not url.startswith("s3://") or not bucket or not sep:
        raise ValueError("an S3 location is s3://bucket/key")
    return bucket, key


def read_json(store: Store, url: str) -> object:
    """The JSON document at `url`. A missing or malformed object raises; callers treat it as unknown."""
    return json.loads(store.read(url))


class S3:
    """The `Store` over boto3's S3 client in one region."""

    def __init__(self, region: str, client: Any = None) -> None:  # noqa: ANN401 - boto3 ships untyped clients
        self.client: Any = client or importlib.import_module("boto3").client("s3", region_name=region)

    def read(self, url: str) -> bytes:
        bucket, key = split(url)
        return bytes(self.client.get_object(Bucket=bucket, Key=key)["Body"].read())

    def write(self, url: str, body: bytes) -> None:
        """Replace the JSON object at `url` (the page record the measurement pass publishes)."""
        bucket, key = split(url)
        self.client.put_object(Bucket=bucket, Key=key, Body=body, ContentType="application/json")

    def keys(self, prefix: str) -> list[str]:
        """Every object URL under `prefix`, in key order."""
        bucket, key = split(prefix)
        pages = self.client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=key)
        return sorted(f"s3://{bucket}/{item['Key']}" for page in pages for item in page.get("Contents", []))


class Parameters(Protocol):
    def get_parameter(self, *, Name: str, WithDecryption: bool) -> dict[str, Any]: ...


def parameter(region: str, name: str, ssm: Parameters | None = None) -> str:
    """The decrypted value of the SSM parameter `name`, on the host's instance role."""
    client: Any = ssm or importlib.import_module("boto3").client("ssm", region_name=region)
    return str(client.get_parameter(Name=name, WithDecryption=True)["Parameter"]["Value"])
