"""Every ledger Protocol in praxis is implemented by the one concrete Ledger.

A Protocol method with no concrete implementer passes type checking at every call site that goes
through the Protocol type, so a missing Ledger method only fails on the operator's box. The static
assignments below are checked by basedpyright (strict, tests included); the runtime test covers any
Protocol named ``*Ledger`` added later, so a new one cannot be left without an implementation.
"""
from __future__ import annotations

import importlib
import inspect
import pkgutil
from typing import Protocol

import praxis
from praxis.canary import RequeueOutcomes
from praxis.ledger import Ledger
from praxis.qualify import QualificationLedger


def static_conformance(ledger: Ledger) -> tuple[QualificationLedger, RequeueOutcomes]:
    return ledger, ledger.requeue_outcomes


def _ledger_protocols() -> list[type]:
    found: list[type] = []
    for module in pkgutil.iter_modules(praxis.__path__, "praxis."):
        for _, value in inspect.getmembers(importlib.import_module(module.name), inspect.isclass):
            if (value.__name__.endswith("Ledger") and value is not Ledger
                    and Protocol in getattr(value, "__mro__", ()) and value.__module__ == module.name):
                found.append(value)
    return found


def test_missing_ledger_method_every_ledger_protocol_is_implemented() -> None:
    protocols = _ledger_protocols()
    assert protocols, "expected at least one ledger Protocol"
    for protocol in protocols:
        attrs = vars(protocol)
        members = [name for name in attrs if not name.startswith("_") and callable(attrs[name])]
        missing = [name for name in members if not callable(getattr(Ledger, name, None))]
        assert not missing, f"{protocol.__module__}.{protocol.__qualname__}: Ledger lacks {missing}"
        for name in members:
            want = list(inspect.signature(attrs[name]).parameters)
            have = list(inspect.signature(getattr(Ledger, name)).parameters)
            assert have[:len(want)] == want, f"{protocol.__qualname__}.{name}: {have} != {want}"

