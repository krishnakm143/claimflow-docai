"""Payout calculation: documented loss -> deductible -> coinsurance -> coverage limit."""
from __future__ import annotations

from .schemas import Payout


def calculate_payout(documented: float, deductible: float, coinsurance: float = 1.0,
                     coverage_limit: float = float("inf")) -> Payout:
    after_deductible = max(documented - deductible, 0.0)
    insurer_share = after_deductible * coinsurance
    payable = round(min(insurer_share, coverage_limit), 2)
    capped = insurer_share > coverage_limit
    explanation = (
        f"{documented:,.2f} documented - {deductible:,.2f} deductible = {after_deductible:,.2f}; "
        f"x {coinsurance:.0%} insurer share = {insurer_share:,.2f}"
        + (f"; capped at coverage limit {coverage_limit:,.2f}" if capped else "")
    )
    return Payout(documented_amount=round(documented, 2), deductible=deductible, coinsurance=coinsurance,
                  coverage_limit=coverage_limit, payable=payable, capped_by_limit=capped,
                  explanation=explanation)
