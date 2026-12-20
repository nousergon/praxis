"""Static conformance of the concrete Ledger to the ledger Protocols that callers type against.

A Protocol method with no concrete implementer passes type checking at every call site that goes
through the Protocol type, so a missing Ledger method only fails on the operator's box. This module
has no runtime test: strict basedpyright (which checks tests/) applies PEP 544 structural typing to
``conformance``'s return, so ``Ledger`` must satisfy each listed Protocol, inherited and data members
and call signatures included. A new ledger Protocol is added to the return annotation.
"""
from __future__ import annotations

from praxis.canary import RequeueOutcomes
from praxis.ledger import Ledger
from praxis.qualify import QualificationLedger


def conformance(ledger: Ledger) -> tuple[QualificationLedger, RequeueOutcomes]:
    """Statically checked: each element is the Ledger (or its method) as one Protocol."""
    return ledger, ledger.requeue_outcomes
