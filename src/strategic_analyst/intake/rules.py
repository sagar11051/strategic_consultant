"""
Checks on an extracted booking. Plain code, no model: the same input always gives the same answer, and
an operator can be told exactly why an order was held.

An issue is either `block` (must be fixed before the order can be accepted) or `check` (a person should
look, and may accept it as it is).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class Field:
    name: str
    label: str
    hint: str
    required: bool = False


FIELDS: tuple[Field, ...] = (
    Field("customer", "Customer", "company placing the booking", required=True),
    Field("customer_ref", "Customer reference", "their booking or order number", required=True),
    Field("pickup_location", "Pickup", "city and country, or port", required=True),
    Field("pickup_date", "Pickup date", "YYYY-MM-DD", required=True),
    Field("delivery_location", "Delivery", "city and country, or port", required=True),
    Field("delivery_date", "Delivery date", "YYYY-MM-DD"),
    Field("goods", "Goods", "short description of the cargo", required=True),
    Field("packages", "Packages", "number and type, such as 12 pallets"),
    Field("weight_kg", "Gross weight (kg)", "digits only", required=True),
    Field("container_no", "Container number", "4 letters and 7 digits"),
    Field("incoterm", "Incoterm", "three-letter code"),
    Field("un_number", "UN number", "4 digits, only for dangerous goods"),
)
FIELD_NAMES = tuple(f.name for f in FIELDS)

INCOTERMS_2020 = {"EXW", "FCA", "CPT", "CIP", "DAP", "DPU", "DDP", "FAS", "FOB", "CFR", "CIF"}
_COMMON_MAX_GROSS_KG = 30_480


def container_check_digit(number: str) -> int:
    """ISO 6346 check digit for the first ten characters of a container number."""
    total = 0
    for position, char in enumerate(number[:10]):
        if char.isdigit():
            value = int(char)
        else:
            # A=10, B=12 … skipping multiples of 11.
            value = ord(char) - ord("A") + 10
            value += (value - 1) // 10
        total += value * 2**position
    return total % 11 % 10


def _parse_date(value: str) -> date | None:
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def check_order(
    fields: dict[str, dict],
    source_text: str,
    *,
    today: date,
    duplicate_of: str | None = None,
    corrected: set[str] = frozenset(),
) -> list[dict]:
    """
    Every issue with an order, in field order.

    `fields` maps name → {"value", "quote"}. `corrected` names the fields a person has set, which no
    longer need to match the source text.
    """
    issues: list[dict] = []
    values = {name: str(fields.get(name, {}).get("value", "")).strip() for name in FIELD_NAMES}

    def add(field: str, level: str, message: str) -> None:
        issues.append({"field": field, "level": level, "message": message})

    source = _squash(source_text)
    for f in FIELDS:
        value = values[f.name]
        if not value:
            if f.required:
                add(f.name, "block", f"{f.label} is missing.")
            continue
        quote = _squash(str(fields[f.name].get("quote", "")))
        if f.name not in corrected and (not quote or quote not in source):
            add(f.name, "check", "This value could not be matched to words in the email. Check it.")

    pickup, delivery = _parse_date(values["pickup_date"]), _parse_date(values["delivery_date"])
    for name, parsed in (("pickup_date", pickup), ("delivery_date", delivery)):
        if values[name] and parsed is None:
            add(name, "block", f"'{values[name]}' is not a date in YYYY-MM-DD form.")
    if pickup and delivery and delivery < pickup:
        add("delivery_date", "block", "Delivery is before pickup.")
    if pickup and pickup < today:
        add("pickup_date", "check", "Pickup date has already passed.")

    if values["weight_kg"]:
        try:
            weight = float(values["weight_kg"])
        except ValueError:
            add("weight_kg", "block", "Weight must be a number of kilograms.")
        else:
            if not 0 < weight < float("inf"):
                add("weight_kg", "block", "Weight must be more than zero.")
            elif weight > _COMMON_MAX_GROSS_KG:
                add("weight_kg", "check", "Above 30,480 kg, a common maximum gross weight for one container.")

    if number := re.sub(r"[\s-]", "", values["container_no"]).upper():
        if not re.fullmatch(r"[A-Z]{3}[UJZ]\d{7}", number):
            add("container_no", "block", "Not a container number: expected 4 letters, then 7 digits.")
        elif (expected := container_check_digit(number)) != int(number[-1]):
            add(
                "container_no",
                "block",
                f"Check digit is {number[-1]} but should be {expected}. Likely a typo.",
            )

    if values["incoterm"] and values["incoterm"].upper()[:3] not in INCOTERMS_2020:
        add("incoterm", "block", f"'{values['incoterm']}' is not an Incoterms 2020 code.")

    if values["un_number"]:
        if re.fullmatch(r"(UN)?\s?\d{4}", values["un_number"], re.IGNORECASE):
            add("un_number", "check", "Dangerous goods. Confirm the UN number and the declaration.")
        else:
            add("un_number", "block", "A UN number has four digits.")

    if duplicate_of:
        add("customer_ref", "check", f"Same customer and reference as an order received {duplicate_of}.")

    order = {name: i for i, name in enumerate(FIELD_NAMES)}
    return sorted(issues, key=lambda i: order[i["field"]])


def status_for(issues: list[dict]) -> str:
    return "needs_review" if issues else "ready"
