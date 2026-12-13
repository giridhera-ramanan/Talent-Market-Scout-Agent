"""Optional currency conversion (public ECB-based rates via frankfurter.dev, no key).

Adzuna reports pay in the country's local currency. If the user asks for a different
currency we multiply the final figures by one rate and say so in the run notes.
On any failure we return None and the caller reports in local currency instead.
"""
from __future__ import annotations

from typing import Optional

import requests


def get_rate(base: str, target: str, timeout: float = 10.0) -> Optional[dict]:
    if base == target:
        return None
    try:
        r = requests.get(
            "https://api.frankfurter.dev/v1/latest",
            params={"base": base, "symbols": target}, timeout=timeout,
        )
        r.raise_for_status()
        data = r.json()
        return {"from": base, "to": target, "rate": float(data["rates"][target]),
                "date": data.get("date"), "source": "frankfurter.dev (ECB reference rates)"}
    except Exception:
        return None
