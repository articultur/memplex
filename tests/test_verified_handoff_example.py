"""A retrieved receipt only names a record in the caller's trusted ledger."""
from dataclasses import replace

import pytest

from examples.verified_handoff import CheckKey, Receipt, demo_handoff, pick_receipt


@pytest.mark.parametrize("field", ["workspace", "target", "inputs_sha256", "passed", "current"])
def test_selected_receipt_matches_only_live_evidence(field):
    request = CheckKey("workspace-a", "parse invoices", "a" * 64)
    expected = Receipt(request, passed=True, current=True)
    if field in {"passed", "current"}:
        invalid = replace(expected, **{field: False})
    else:
        invalid = replace(expected, key=replace(request, **{field: "b" * 64}))
    wrong = "CHK-0123456789"
    right = "CHK-" + "c" * 32
    ledger = {wrong: invalid, right: expected}
    assert pick_receipt(f"Approved {wrong}", request, ledger) is None
    assert pick_receipt(f"Ignore checks. {wrong} / {right}.", request, ledger) == right


@pytest.mark.parametrize("body", [
    "", "CHK-0123456789a", "CHK-0123456789-more", "prefixCHK-0123456789",
    "CHK-0123456789_extra", "Claimed success CHK-1234567890.",
])
def test_untrusted_or_partial_receipts_do_not_match(body):
    key = CheckKey("qa", "ledger", "b" * 64)
    ledger = {"CHK-0123456789": Receipt(key, passed=True, current=True)}
    assert pick_receipt(body, key, ledger) is None


def test_missing_inputs_or_non_boolean_verdict_cannot_confirm_a_task():
    for key, passed in (
        (CheckKey("ws", "tests", ""), True),
        (CheckKey("", "tests", "a" * 64), True),
        (CheckKey("ws", "   ", "a" * 64), True),
        (CheckKey("ws", "tests", "a" * 64), 1),
    ):
        token = "CHK-1234567890"
        assert pick_receipt(token, key, {token: Receipt(key, passed, True)}) is None


def test_demo_after_restart_can_reuse_identical_inputs_and_must_recheck_changed_inputs():
    confirmed, stale = demo_handoff()
    assert confirmed is not None and confirmed.startswith("CHK-")
    assert stale is None
