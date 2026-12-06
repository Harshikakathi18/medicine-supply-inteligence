"""Formatting helpers for Indian Rupee (INR) currency display."""

from __future__ import annotations


def format_inr(amount: float, decimals: int | None = None) -> str:
    """Format a numeric amount in Indian Rupees with Indian digit grouping.

    Examples:
        >>> format_inr(338550)
        '₹3,38,550'
        >>> format_inr(1234567.5, decimals=2)
        '₹12,34,567.50'
    """
    value = float(amount)
    negative = value < 0
    abs_val = abs(value)

    if decimals is None:
        decimals = 0 if abs(abs_val - round(abs_val)) < 1e-6 else 2

    formatted = f"{abs_val:.{decimals}f}"
    if "." in formatted:
        int_part, dec_part = formatted.split(".")
        dec_suffix = f".{dec_part}"
    else:
        int_part = formatted
        dec_suffix = ""

    if len(int_part) <= 3:
        grouped = int_part
    else:
        last_three = int_part[-3:]
        remaining = int_part[:-3]
        groups: list[str] = []
        while len(remaining) > 2:
            groups.append(remaining[-2:])
            remaining = remaining[:-2]
        if remaining:
            groups.append(remaining)
        grouped = ",".join(reversed(groups)) + "," + last_three

    prefix = "-₹" if negative else "₹"
    return f"{prefix}{grouped}{dec_suffix}"
