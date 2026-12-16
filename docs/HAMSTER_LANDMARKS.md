# Proposed hamster landmark schema (`hamster-landmarks/0-proposal`)

**Status: a design proposal.** No pretrained model produces these landmarks, no hamster frames have been annotated with them, and no mapping from the
mouse model's 27 landmarks (7 of them tail) to this schema is established or claimed. Implementing it needs annotated hamster data, a trained model and
independent validation (`MODEL_SURVEY.md`, `VALIDATION.md`). Machine-readable copy: `src/hamstersense/health/landmarks.py`.

Design rules: names are not mouse names; one tail landmark only (hamster tails are vestigial); every landmark is justified by a health domain; a landmark
that cannot be placed because it is hidden is **unknown**, never "inactive" or "normal".

| Landmark | Views | Health domains it would inform |
|---|---|---|
| nose_tip | top, side | respiratory, face, posture/balance, behaviour |
| eye_left, eye_right | top, side | face |
| ear_left, ear_right | top, side | face |
| cheek_left, cheek_right | top | feeding/hydration, face |
| neck_base | top, side | posture/balance, mobility/gait |
| spine_mid | top, side | posture/balance, coat/condition, activity/rest |
| rump | top, side | posture/balance, elimination, coat/condition |
| flank_left, flank_right | top | respiratory, coat/condition, weight |
| forepaw_left, forepaw_right | top, side | mobility/gait, feeding/hydration, behaviour |
| hindpaw_left, hindpaw_right | top, side | mobility/gait |
| tail_stub | top, side | elimination |

Examples of what a validated model could later derive (all **not available today**): body outline and silhouette area over time (weight evolution proxy,
needs calibration), back-line curvature (hunched posture), paw trajectories (gait), cheek width (pouch fullness), flank movement (respiratory rate
candidate; needs a frame rate high enough and a validation against reference counts), time stationary (activity/rest). None of these is implemented;
each would stay grey until independently validated.
