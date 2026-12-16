"""Registry of analysis engines. Engines are replaceable plug-ins behind ``pose.protocol``; none of them decides a health status.

Every engine is listed with an honest status. ``validated_domains`` is the set of health domains for which independent validation evidence exists
for that engine; it is empty for every engine today, which is why every automated indicator is GREY.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EngineInfo:
    id: str
    label: str
    role: str  # experimental_baseline | test_only | planned
    species: str
    note: str
    available: bool
    validated_domains: tuple[str, ...] = ()


ENGINES: tuple[EngineInfo, ...] = (
    EngineInfo("superanimal_topviewmouse_hrnet_w32", "SuperAnimal-TopViewMouse (DeepLabCut 3.0.3)", "experimental_baseline", "laboratory mouse (not hamster)",
               "Trained on laboratory mice, 27 landmarks of which 7 are tail. Kept as the experimental baseline; it is NOT the health-monitoring engine and "
               "no hamster suitability is claimed. Weights are licensed separately (non-commercial terms per the model card; see pose/dlc.py LICENSE_NOTE).", True),
    EngineInfo("synthetic", "Synthetic test engine", "test_only", "none", "Deterministic generator used by CPU CI. Never a real measurement.", True),
    EngineInfo("hamster_custom_dlc_or_sleap", "Hamster-specific model (custom training)", "planned", "hamster",
               "Requires annotated hamster data, training, and independent validation. Not implemented. See docs/MODEL_SURVEY.md.", False),
)


def get(engine_id: str) -> EngineInfo | None:
    return next((e for e in ENGINES if e.id == engine_id), None)


def can_inform_health(engine_id: str, domain: str) -> bool:
    e = get(engine_id)
    return bool(e and e.available and domain in e.validated_domains)
