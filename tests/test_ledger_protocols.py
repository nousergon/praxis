"""Every ledger Protocol in praxis is implemented by the one concrete Ledger.

A Protocol method with no concrete implementer passes type checking at every call site that goes
through the Protocol type, so a missing Ledger method only fails on the operator's box. Conformance
is PEP 544 structural typing: ``conformance``'s return annotation lists each ledger Protocol, and
basedpyright (strict, tests included) checks that ``Ledger`` satisfies it, inherited and data members
and call signatures included. The runtime test only checks that list is complete: any Protocol named
``*Ledger`` in the package must appear in it, so a new one cannot go unchecked.
"""
from __future__ import annotations

import importlib
import inspect
import pkgutil
from typing import get_args, get_type_hints

import praxis
from praxis.canary import RequeueOutcomes
from praxis.ledger import Ledger
from praxis.qualify import QualificationLedger


def conformance(ledger: Ledger) -> tuple[QualificationLedger, RequeueOutcomes]:
    """Statically checked: each element is the Ledger (or its method) as one Protocol."""
    return ledger, ledger.requeue_outcomes


def _ledger_protocols() -> set[type]:
    found: set[type] = set()
    for module in pkgutil.iter_modules(praxis.__path__, "praxis."):
        for _, value in inspect.getmembers(importlib.import_module(module.name), inspect.isclass):
            if (value.__module__ == module.name and value.__name__.endswith("Ledger")
                    and getattr(value, "_is_protocol", False)):
                found.add(value)
    return found


def test_missing_ledger_method_every_ledger_protocol_is_statically_checked() -> None:
    checked = set(get_args(get_type_hints(conformance)["return"]))
    protocols = _ledger_protocols()
    assert QualificationLedger in protocols
    unchecked = sorted(f"{p.__module__}.{p.__qualname__}" for p in protocols - checked)
    assert not unchecked, f"add to conformance() so basedpyright checks Ledger against: {unchecked}"
