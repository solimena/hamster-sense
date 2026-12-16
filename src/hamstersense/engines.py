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
    role: str  # experimental_baseline | candidate_unevaluated | baseline | test_only | planned
    species: str
    note: str
    available: bool
    validated_domains: tuple[str, ...] = ()


ENGINES: tuple[EngineInfo, ...] = (
    EngineInfo("superanimal_topviewmouse_hrnet_w32", "SuperAnimal-TopViewMouse (DeepLabCut 3.0.3)", "experimental_baseline", "laboratory mouse (not hamster)",
               "Trained on laboratory mice, 27 landmarks of which 7 are tail. Kept as the experimental baseline; it is NOT the health-monitoring engine and "
               "no hamster suitability is claimed. Weights are licensed separately (non-commercial terms per the model card; see pose/dlc.py LICENSE_NOTE).", True),
    EngineInfo("owlv2_sam2.1", "OWLv2 detection + SAM 2.1 tracking", "candidate_unevaluated", "any (open vocabulary)",
               "Detection-first identification candidate. Licences read from the model cards/README (Apache-2.0). NOT evaluated on hamster recordings; Colab T4 feasibility NOT measured. "
               "Not selected as the default engine.", False),
    EngineInfo("groundingdino_sam2.1", "Grounding DINO detection + SAM 2.1 tracking", "candidate_unevaluated", "any (open vocabulary)",
               "As above, with a heavier text-grounded detector. NOT evaluated; not selected.", False),
    EngineInfo("tap_sam2.1", "One-tap selection + SAM 2.1 tracking", "candidate_unevaluated", "any",
               "Fallback when automatic detection fails: the owner taps the animal. NOT evaluated; not selected.", False),
    EngineInfo("motion_mog2", "Basic motion follower (background subtraction)", "baseline", "any moving animal",
               "Classical baseline with no model. Follows moving objects only; a still animal disappears. Used only as the lower bound and as the fallback when no model is installed.", True),
    EngineInfo("synthetic", "Synthetic test engine", "test_only", "none", "Deterministic generator used by CPU CI. Never a real measurement.", True),
    EngineInfo("hamster_custom_dlc_or_sleap", "Hamster-specific model (custom training)", "planned", "hamster",
               "Requires annotated hamster data, training, and independent validation. Not implemented. See docs/MODEL_SURVEY.md.", False),
)


def get(engine_id: str) -> EngineInfo | None:
    return next((e for e in ENGINES if e.id == engine_id), None)


def can_inform_health(engine_id: str, domain: str) -> bool:
    e = get(engine_id)
    return bool(e and e.available and domain in e.validated_domains)
