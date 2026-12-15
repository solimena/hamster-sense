"""Annotation-landmark -> model-landmark mappings used ONLY by the evaluator.

Exports always keep native landmarks. The DLC mapping is a PROPOSAL awaiting human review of
anatomical correspondence between mouse model keypoints and dwarf-hamster landmark definitions
(FR-03); results computed with it must be labelled accordingly.
"""

MAPPINGS = {
    "synthetic": {
        "status": "identity (synthetic test fixture)",
        "map": {k: k for k in ("snout", "left_ear", "right_ear", "torso_center", "tail_base")},
    },
    "dlc-topviewmouse": {
        "status": "proposed_unconfirmed: correspondence to hamster anatomy not yet reviewed by a human",
        "map": {
            "snout": "nose",
            "left_ear": "left_ear",
            "right_ear": "right_ear",
            "torso_center": "mouse_center",
            "tail_base": "tail_base",
        },
    },
}
