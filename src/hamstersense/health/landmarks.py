"""Proposed hamster-specific anatomical landmark schema, linked to the health domains it would serve.

STATUS: a DESIGN proposal. No pretrained model outputs these landmarks, none has been annotated or validated, and no mapping from the mouse model
(SuperAnimal-TopViewMouse, 27 landmarks of which 7 are tail) to this schema is established or claimed. Using it needs new annotated hamster data
and a trained, independently validated model (see docs/MODEL_SURVEY.md). Names are deliberately not mouse names.
"""
from __future__ import annotations

SCHEMA_VERSION = "hamster-landmarks/0-proposal"

# name -> (description, views where it can be annotated, domains it informs)
LANDMARKS: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
    "nose_tip": ("Tip of the nose", ("top", "side"), ("respiratory", "face", "posture_balance", "behaviour")),
    "eye_left": ("Centre of the left eye", ("top", "side"), ("face",)),
    "eye_right": ("Centre of the right eye", ("top", "side"), ("face",)),
    "ear_left": ("Base of the left ear", ("top", "side"), ("face",)),
    "ear_right": ("Base of the right ear", ("top", "side"), ("face",)),
    "cheek_left": ("Widest point of the left cheek pouch", ("top",), ("feeding_hydration", "face")),
    "cheek_right": ("Widest point of the right cheek pouch", ("top",), ("feeding_hydration", "face")),
    "neck_base": ("Junction of head and trunk", ("top", "side"), ("posture_balance", "mobility_gait")),
    "spine_mid": ("Midpoint of the back", ("top", "side"), ("posture_balance", "coat_condition", "activity_rest")),
    "rump": ("Highest point of the hindquarters", ("top", "side"), ("posture_balance", "elimination", "coat_condition")),
    "flank_left": ("Widest point of the left flank", ("top",), ("respiratory", "coat_condition", "weight")),
    "flank_right": ("Widest point of the right flank", ("top",), ("respiratory", "coat_condition", "weight")),
    "forepaw_left": ("Left forepaw", ("top", "side"), ("mobility_gait", "feeding_hydration", "behaviour")),
    "forepaw_right": ("Right forepaw", ("top", "side"), ("mobility_gait", "feeding_hydration", "behaviour")),
    "hindpaw_left": ("Left hindpaw", ("top", "side"), ("mobility_gait",)),
    "hindpaw_right": ("Right hindpaw", ("top", "side"), ("mobility_gait",)),
    "tail_stub": ("Tip of the short tail stub (one landmark; hamster tails are vestigial)", ("top", "side"), ("elimination",)),
}

MOUSE_TAIL_NAMES = ("tail_base", "tail1", "tail2", "tail3", "tail4", "tail5", "tail_end")


def domains_covered() -> set[str]:
    return {d for _d, _v, ds in LANDMARKS.values() for d in ds}
