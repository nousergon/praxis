"""Praxis: a deterministic control plane for multi-model coding-agent sweeps."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("praxis-sweep")
except PackageNotFoundError:
    __version__ = "0+unknown"
