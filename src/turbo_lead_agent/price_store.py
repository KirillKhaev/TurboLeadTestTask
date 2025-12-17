from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from difflib import SequenceMatcher
from typing import Iterable


def _norm(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^\w\s]+", " ", s) 
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _norm_compact(s: str) -> str:
    return re.sub(r"\s+", "", _norm(s))


def _similar(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


@dataclass(frozen=True)
class PriceItem:
    category: str
    service: str
    price: int


class PriceStore:
    def __init__(self, items: list[PriceItem]):
        self.items = items

    @classmethod
    def from_csv(cls, path: str | Path) -> "PriceStore":
        path = Path(path)
        items: list[PriceItem] = []

        last_category = ""
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                cat = (row.get("Категория") or "").strip()
                svc = (row.get("Услуга") or "").strip()
                price_raw = (row.get("Цена") or "").strip()

                if cat:
                    last_category = cat
                cat = last_category

                if not svc:
                    continue

                try:
                    price = int(float(price_raw))
                except Exception:
                    continue

                items.append(PriceItem(category=cat, service=svc, price=price))

        return cls(items)

    def categories(self) -> list[str]:
        seen = []
        for it in self.items:
            if it.category and it.category not in seen:
                seen.append(it.category)
        return seen

    def find_by_category(self, query: str, limit: int = 20) -> list[PriceItem]:
        q = _norm(query)
        out: list[tuple[float, PriceItem]] = []
        for it in self.items:
            if not it.category:
                continue
            score = max(_similar(_norm(it.category), q), _similar(_norm_compact(it.category), _norm_compact(q)))
            if score >= 0.62:
                out.append((score, it))
        out.sort(key=lambda x: x[0], reverse=True)
        return [x[1] for x in out[:limit]]

    def find_services(self, query: str, limit: int = 8) -> list[PriceItem]:
        q1 = _norm(query)
        q2 = _norm_compact(query)
        exact = []
        for it in self.items:
            if _norm_compact(it.service) == q2:
                exact.append(it)
        if exact:
            return exact[:limit]

        scored: list[tuple[float, PriceItem]] = []
        for it in self.items:
            s1 = _norm(it.service)
            s2 = _norm_compact(it.service)

            score = max(_similar(s1, q1), _similar(s2, q2))

            if q2 and q2 in s2:
                score = max(score, 0.9)

            if score >= 0.60:
                scored.append((score, it))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [x[1] for x in scored[:limit]]
