"""Every ledger Protocol in praxis is implemented by the one concrete Ledger.

A Protocol method with no concrete implementer passes type checking at every call site that goes
through the Protocol type, so a missing Ledger method only fails on the operator's box. Conformance
is PEP 544 structural typing: ``conformance``'s return annotation lists each ledger Protocol, and
basedpyright (strict, tests included) checks that ``Ledger`` satisfies it, inherited and data members
and call signatures included. The runtime test only checks that list is complete: any Protocol named
``*Ledger`` anywhere in the package (root and nested modules) must appear in it, so a new one
cannot go unchecked.
"""
from __future__ import annotations

import importlib
import inspect
import pkgutil
import sys
from pathlib import Path
from types import ModuleType
from typing import get_args, get_type_hints

import pytest

import praxis
from praxis.canary import RequeueOutcomes
from praxis.ledger import Ledger
from praxis.qualify import QualificationLedger


def conformance(ledger: Ledger) -> tuple[QualificationLedger, RequeueOutcomes]:
    """Statically checked: each element is the Ledger (or its method) as one Protocol."""
    return ledger, ledger.requeue_outcomes


def ledger_protocols(package: ModuleType) -> set[type]:
    """Every Protocol named ``*Ledger`` defined in the package root or any module below it."""
    modules = [package] + [importlib.import_module(info.name) for info in
                           pkgutil.walk_packages(package.__path__, package.__name__ + ".")]
    return {value for module in modules
            for _, value in inspect.getmembers(module, inspect.isclass)
            if value.__module__ == module.__name__ and value.__name__.endswith("Ledger")
            and getattr(value, "_is_protocol", False)}


def test_discovery_reaches_the_package_root_and_nested_modules(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = "from typing import Protocol\n\nclass {0}(Protocol):\n    def write(self) -> None: ...\n"
    nested = tmp_path / "pkgfix" / "plugins"
    nested.mkdir(parents=True)
    (tmp_path / "pkgfix" / "__init__.py").write_text(source.format("RootLedger"))
    (nested / "__init__.py").write_text("")
    (nested / "deep.py").write_text(source.format("DeepLedger"))
    monkeypatch.setattr(sys, "path", [str(tmp_path), *sys.path])
    found = ledger_protocols(importlib.import_module("pkgfix"))
    assert sorted(p.__name__ for p in found) == ["DeepLedger", "RootLedger"]


def test_missing_ledger_method_every_ledger_protocol_is_statically_checked() -> None:
    checked = set(get_args(get_type_hints(conformance)["return"]))
    protocols = ledger_protocols(praxis)
    assert QualificationLedger in protocols
    unchecked = sorted(f"{p.__module__}.{p.__qualname__}" for p in protocols - checked)
    assert not unchecked, f"add to conformance() so basedpyright checks Ledger against: {unchecked}"
