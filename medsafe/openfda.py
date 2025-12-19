from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import requests

OPENFDA_LABEL_ENDPOINT = "https://api.fda.gov/drug/label.json"


@dataclass(frozen=True)
class OpenFDALabel:
    """Thin wrapper around an OpenFDA /drug/label record."""

    raw: dict[str, Any]

    @property
    def set_id(self) -> str | None:
        return self.raw.get("set_id")

    @property
    def effective_time(self) -> str | None:
        return self.raw.get("effective_time")

    @property
    def openfda(self) -> dict[str, Any]:
        return self.raw.get("openfda") or {}

    @property
    def generic_names(self) -> list[str]:
        return list(self.openfda.get("generic_name") or [])

    @property
    def brand_names(self) -> list[str]:
        return list(self.openfda.get("brand_name") or [])

    def best_name(self) -> str:
        if self.generic_names:
            return self.generic_names[0]
        if self.brand_names:
            return self.brand_names[0]
        return "unknown"


def _raise_for_openfda_error(payload: dict[str, Any]) -> None:
    # OpenFDA error payloads look like: {"error": {"message": "..."}}
    if "error" in payload:
        msg = payload.get("error", {}).get("message")
        raise RuntimeError(f"OpenFDA error: {msg}")


def search_label_by_name(name: str, limit: int = 1) -> list[OpenFDALabel]:
    """Search labels by generic_name OR brand_name."""

    # NOTE: OpenFDA search syntax; quote values for exact match-like behavior.
    search = (
        f'openfda.generic_name:"{name}" OR openfda.brand_name:"{name}" '
        f'OR openfda.substance_name:"{name}"'
    )

    resp = requests.get(
        OPENFDA_LABEL_ENDPOINT,
        params={"search": search, "limit": str(limit)},
        timeout=30,
    )
    resp.raise_for_status()
    payload = resp.json()
    _raise_for_openfda_error(payload)

    results = payload.get("results") or []
    return [OpenFDALabel(raw=r) for r in results]


def download_labels(names: Iterable[str], out_dir: Path, per_name_limit: int = 1) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for name in names:
        labels = search_label_by_name(name=name, limit=per_name_limit)
        if not labels:
            continue

        for idx, label in enumerate(labels):
            safe_name = "".join(ch for ch in name.lower().strip() if ch.isalnum() or ch in ("-", "_"))
            set_id = label.set_id or f"no_set_id_{idx}"
            path = out_dir / f"{safe_name}__{set_id}.json"
            path.write_text(json.dumps(label.raw, ensure_ascii=False, indent=2), encoding="utf-8")
            written.append(path)

    return written
