"""Amenity premiums, net-effective cost and deal scoring.

Rentcast listings carry no amenity data, so the model's estimate reflects a
*typical* comparable listing. Amenities are applied on top as transparent,
adjustable percentage premiums.

Defaults: where a published NYC estimate exists it anchors the default, discounted
heavily because (a) amenities come bundled, so each raw estimate also captures the
others, and (b) the model already prices building age, renovation, elevator and new
construction. Everything else is a rule of thumb. PREMIUM_SOURCES documents each
one and is shown as a tooltip in the dashboard. A Census AHS fit was tried and
rejected (see scripts/fit_amenity_premiums.py).

Laundry and private outdoor space are single choices, so their premiums can't stack.
Elevator vs. walk-up is NOT listed: the model learns it from the PLUTO building
class (D = elevator building, C = walk-up).
"""
from __future__ import annotations

from dataclasses import dataclass

LAUNDRY_OPTIONS = ["No laundry", "Laundry in building", "In-unit washer/dryer"]
DEFAULT_LAUNDRY_PCT: dict[str, float] = {
    "No laundry": 0.0,
    "Laundry in building": 1.0,
    "In-unit washer/dryer": 5.0,
}
OUTDOOR_OPTIONS = ["No private outdoor space", "Balcony", "Private backyard"]
DEFAULT_OUTDOOR_PCT: dict[str, float] = {
    "No private outdoor space": 0.0,
    "Balcony": 2.0,
    "Private backyard": 6.0,
}
DEFAULT_PREMIUMS_PCT: dict[str, float] = {
    "Dishwasher": 2.0,
    "Central air": 2.0,
    "Doorman": 5.0,
    "Gym": 2.0,
    "Shared roof deck / yard": 1.0,
    "Recently renovated unit": 4.0,
}


PREMIUM_SOURCES: dict[str, str] = {
    "Laundry in building": "Rule of thumb. No published NYC rental estimate found.",
    "In-unit washer/dryer": "StreetEasy's 2025 rental analysis found about +12% (raw). Discounted heavily: washer/dryers "
                            "come bundled with newer, renovated buildings, which the model already prices.",
    "Balcony": "Rule of thumb. No published NYC estimate separates balconies.",
    "Private backyard": "Rule of thumb. No published NYC estimate separates backyards.",
    "Dishwasher": "StreetEasy found +9% (raw, condo/co-op sales). Discounted heavily: dishwashers come bundled "
                  "with renovations and new buildings.",
    "Central air": "Rule of thumb. A Census housing-survey estimate was inconclusive.",
    "Doorman": "Priceonomics found about +$260/month in NYC; StreetEasy +10.9% (raw, sales). Discounted because "
               "the model already prices elevator buildings and building size.",
    "Gym": "Rule of thumb.",
    "Shared roof deck / yard": "Rule of thumb.",
    "Recently renovated unit": "Rule of thumb. Building-level renovation is already in the model; this covers the unit itself.",
}


def amenity_adjustment(base: float, selected: list[str], premiums_pct: dict[str, float]) -> dict[str, float]:
    """Dollar premium per selected amenity (incl. the laundry and outdoor choices), as % of the P50 estimate."""
    return {a: base * premiums_pct[a] / 100 for a in selected if premiums_pct.get(a, 0.0)}


@dataclass
class CostInputs:
    rent: float
    lease_months: int = 12
    free_months: float = 0.0
    broker_fee: float = 0.0       # paid by tenant, one-time
    other_upfront: float = 0.0    # application/move-in fees
    monthly_fees: float = 0.0     # amenity/pet fees
    utilities: float = 0.0        # if not included in rent


def net_effective(c: CostInputs) -> dict[str, float]:
    """Monthly cost measures, all spread over the lease.

    net_effective_rent: rent after free months.
    effective_cost:     + broker/move-in fees + monthly fees. Comparable to the fair-rent
                        estimate, so it's what deals are scored on (utilities excluded).
    all_in_monthly:     + utilities you pay separately.
    """
    lease_rent = c.rent * (c.lease_months - c.free_months)
    ner = lease_rent / c.lease_months
    effective = (lease_rent + c.broker_fee + c.other_upfront) / c.lease_months + c.monthly_fees
    return {"net_effective_rent": ner, "effective_cost": effective, "all_in_monthly": effective + c.utilities}


def deal_score(effective_cost: float, fair_mid: float) -> float:
    """Share below the fair middle estimate (positive = cheaper than fair = better deal)."""
    return (fair_mid - effective_cost) / fair_mid


def verdict(cost: float, lo: float, hi: float) -> str:
    return "Below market" if cost < lo else "Above market" if cost > hi else "Within fair range"
