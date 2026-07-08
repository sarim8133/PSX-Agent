from __future__ import annotations
import pytest
from psxq.models import Record


@pytest.fixture
def recs() -> list[Record]:
    """Tiny synthetic corpus. Tests exercise CODE, not the real answer key."""
    return [
        Record(doc_id="d1", listing_date="2026-06-02", company_name="Alpha Ltd",
               subject="Dividend declared", announcement_signals=["Dividend"],
               is_actionable_signal=True,
               financials={"payout_amount": 5.0, "currency": "PKR"}),
        Record(doc_id="d2", listing_date="2026-06-03", company_name="Beta Ltd",
               subject="Dividend declared", announcement_signals=["Dividend"],
               is_actionable_signal=True,
               financials={"payout_amount": 9.0, "currency": "PKR"}),
        Record(doc_id="d3", listing_date="2026-06-04", company_name="Beta Ltd",
               subject="Board meeting notice", announcement_signals=["Board Meeting"],
               is_actionable_signal=True),
        Record(doc_id="d4", listing_date="2026-06-05", company_name="Gamma Ltd",
               subject="Board meeting notice", announcement_signals=["Board Meeting"],
               is_actionable_signal=False),
    ]
