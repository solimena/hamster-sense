# Landmark definitions and mapping (HS-001)

**Status: PROPOSED, NOT CONFIRMED.** Nobody has yet signed off these definitions or the correspondence to the model's
native keypoints. Until a human records a sign-off (below), the evaluator cannot produce a gate result.

## Why this matters
The SuperAnimal-TopViewMouse model card (https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-TopViewMouse)
does not define `left_ear`, `right_ear`, `mouse_center` or `tail_base`, only mentions a keypoint guide image and that placement may vary by
annotator. Native names are therefore **not** assumed to mean what a hamster annotator means. The model also has separate
`left_ear_tip` / `right_ear_tip` keypoints, so "ear" is ambiguous without a definition. Dwarf hamsters have a very short tail:
tail points may be unsuitable (FR-03) and a tail-based denominator may be unavailable often (reported, never imputed).

## Annotation landmarks (proposed; fixed for a whole pilot)
Top-down fixed-camera frames; left/right are the **animal's** left/right; pixels of the decoded frame, origin top-left.

| Landmark | Role | Proposed definition (to confirm) | Mark `occluded`/`not_applicable` when |
|---|---|---|---|
| `snout` | core | most rostral point of the nose (tip of the snout) | the nose tip is hidden or out of frame |
| `left_ear_base` | core | centre of the left ear's attachment to the head, where the ear meets the skull outline (NOT the ear tip) | the ear is folded/hidden so its base cannot be located without guessing |
| `right_ear_base` | core | same, right ear | same |
| `torso_center` | core | midpoint of the dorsal trunk, halfway between the shoulder line and the rump along the body axis | the trunk is occluded (e.g. under a tunnel) |
| `tail_base` | normalization anchor only | posterior-most point of the body at the rump, where the tail attaches (or would attach if the tail is not visible) | the rump is not visible |

Body length used for normalized error = per-frame manual distance `snout` -> `tail_base`; unknown if either is not visible
(that reference point then has no normalized error and is counted as not eligible). Ear tips are not annotated in v0.1.

## Proposed mapping (built-in `dlc-topviewmouse`, unconfirmed)
`snout->nose`, `left_ear_base->left_ear`, `right_ear_base->right_ear`, `torso_center->mouse_center`, `tail_base->tail_base`.
Open questions a human must settle by inspecting the model's predictions on real hamster frames: does native `left_ear`/`right_ear` sit at the
ear base, centre or tip? does `mouse_center` coincide with `torso_center`? is native `tail_base` at the rump when the tail is short?
Left/right handedness (animal's vs image's left) must also be verified.

## Recording a sign-off
Create a mapping JSON (the built-in mapping can never confirm itself) and pass it with `--mapping mapping.json`:
```json
{
  "name": "dlc-topviewmouse-hamster-v1",
  "confirmed": true,
  "confirmed_by": "<pseudonymous id>",
  "confirmed_on": "<YYYY-MM-DD>",
  "definitions_doc": "docs/LANDMARKS.md@<commit>",
  "map": {"snout": "nose", "left_ear_base": "left_ear", "right_ear_base": "right_ear",
          "torso_center": "mouse_center", "tail_base": "tail_base"}
}
```
The tool only records and checks that the sign-off fields are present and the mapped names exist in the model; it does not verify the
anatomy. Any change to a definition or mapping after looking at held-out results must be documented and the held-out data treated as tuning data.
