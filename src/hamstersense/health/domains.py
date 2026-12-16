"""The ten health-observation domains of the product and the traffic-light vocabulary."""
from __future__ import annotations

from enum import Enum

DOMAINS = ("mobility_gait", "posture_balance", "respiratory", "activity_rest", "face", "coat_condition", "feeding_hydration", "weight",
           "behaviour", "elimination")

DOMAIN_NAMES = {
    "en": {"mobility_gait": "Mobility and gait", "posture_balance": "Posture and balance", "respiratory": "Respiratory patterns",
           "activity_rest": "Activity and resting patterns", "face": "Eyes, ears and facial appearance", "coat_condition": "Coat and physical condition",
           "feeding_hydration": "Feeding and hydration", "weight": "Weight evolution", "behaviour": "Behavioural changes", "elimination": "Elimination habits"},
    "it": {"mobility_gait": "Mobilità e andatura", "posture_balance": "Postura ed equilibrio", "respiratory": "Respirazione",
           "activity_rest": "Attività e riposo", "face": "Occhi, orecchie e aspetto del muso", "coat_condition": "Pelo e condizione fisica",
           "feeding_hydration": "Alimentazione e idratazione", "weight": "Evoluzione del peso", "behaviour": "Cambiamenti di comportamento",
           "elimination": "Abitudini di eliminazione"},
}


class Light(str, Enum):
    """GREEN: no anomaly observed within the scope of sufficiently reliable observations. YELLOW: credible observation requiring attention.
    RED: warning signs requiring veterinary attention. GREY: insufficient, unavailable, unsupported or unvalidated information."""
    GREY = "grey"
    GREEN = "green"
    YELLOW = "yellow"
    RED = "red"


class Source(str, Enum):
    """Where an observation comes from. They are never merged silently and are always labelled in the interface."""
    AUTOMATED = "automated"  # produced by a vision engine
    OWNER = "owner_reported"  # typed or ticked by the owner (check-in, diary, weighing)
    VALIDATED = "validated"  # an automated measurement with independent validation evidence for this exact use (none exists yet)


def domain_name(domain: str, lang: str = "en") -> str:
    return DOMAIN_NAMES.get(lang, DOMAIN_NAMES["en"]).get(domain, domain)
