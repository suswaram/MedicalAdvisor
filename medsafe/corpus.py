from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class CorpusDoc:
    text: str
    metadata: dict[str, Any]


DEFAULT_SECTIONS: list[str] = [
    "boxed_warning",
    "warnings_and_cautions",
    "contraindications",
    "drug_interactions",
    "adverse_reactions",
    "dosage_and_administration",
    # Some labels use "pregnancy"; OTC labels often use "pregnancy_or_breast_feeding".
    "pregnancy",
    "pregnancy_or_breast_feeding",
    "use_in_specific_populations",
]


def _as_text(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        return "\n".join(str(x) for x in val if x is not None)
    return str(val)


def load_openfda_label_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def label_to_docs(label: dict[str, Any], source: str, sections: Iterable[str] = DEFAULT_SECTIONS) -> list[CorpusDoc]:
    openfda = label.get("openfda") or {}
    generic = (openfda.get("generic_name") or [None])[0]
    brand = (openfda.get("brand_name") or [None])[0]

    drug_name = generic or brand or "unknown"
    set_id = label.get("set_id")
    effective_time = label.get("effective_time")

    docs: list[CorpusDoc] = []
    for section in sections:
        text = _as_text(label.get(section))
        if not text.strip():
            continue

        docs.append(
            CorpusDoc(
                text=text.strip(),
                metadata={
                    "drug": drug_name,
                    "section": section,
                    "set_id": set_id,
                    "effective_time": effective_time,
                    "source": source,
                },
            )
        )

    return docs


def load_corpus_from_raw_dir(raw_dir: Path, sections: Iterable[str] = DEFAULT_SECTIONS) -> list[CorpusDoc]:
    docs: list[CorpusDoc] = []

    for path in sorted(raw_dir.glob("*.json")):
        label = load_openfda_label_json(path)
        docs.extend(label_to_docs(label, source=str(path), sections=sections))

    return docs
