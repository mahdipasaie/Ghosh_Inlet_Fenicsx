"""The same checks as `python main.py --verify`, one test each."""

import logging

import pytest
from mpi4py import MPI

from solidification.verification import (
    CASES,
    check_case,
    check_conservation,
    check_equilibrium,
    check_refinement,
    check_solid_drag,
    check_time_order,
)

COMM, LOG = MPI.COMM_WORLD, logging.getLogger("tests")


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.title)
def test_weak_form(case):
    for row in check_case(case, COMM):
        assert row["result"] == "PASS", row


@pytest.mark.parametrize(
    "check",
    [
        check_conservation,
        check_solid_drag,
        check_time_order,
        check_equilibrium,
        check_refinement,
    ],
)
def test_complete_solver(check):
    title, quantity, value, passed = check(COMM, LOG)
    assert passed, f"{title}: {quantity} = {value:.3e}"
