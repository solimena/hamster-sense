# Roadmap

| Version | Scope | Exit gate |
|---|---|---|
| 0.1 | HS-001: runnable pose experiment, quality and reproducibility | CPU CI passes; real inference demonstrated or explicitly pending; scientific transfer evaluated with held-out annotations before downstream metrics |
| 0.2 | HS-002: calibrated kinematics/posture | known-trajectory tests and manual comparisons |
| 0.3 | HS-003: behaviour segmentation | validated labels and unknown states |
| 0.4 | HS-004: exploratory respiration/morphology | reference comparison and quality rejection |
| 0.5 | HS-005: individual longitudinal baseline | sufficient coverage and false alert evaluation |
| 0.6 | HS-006: dashboard | clear uncertainty and no diagnostic claims |
| 1.0 | HS-007: continuous monitoring | reliable local recording, retention, recovery and user review |

No delivery dates or claims of clinical efficacy. HS-001 is the only active *engine* task; later engine tasks (HS-002 onward) are placeholders and have not been started.

## Round 10: consumer product layer (in PR #3, by owner instruction)

| Step | Scope | Exit gate |
|---|---|---|
| C-1 | Profile, ten-domain traffic lights from owner check-ins, diary, weight baseline, guidance, expert section (done in PR #3) | CPU CI; browser tests on phone widths |
| C-2 | Real iPhone user acceptance in Colab | the owner confirms the ten-second dashboard and the flows on an iPhone (required before merge) |
| C-3 | Veterinary review of `health/knowledge.py` and the product parameters | written review recorded in `VALIDATION.md` |
| C-4 | Hamster data collection protocol, annotation with `HAMSTER_LANDMARKS.md`, custom model training | consented recordings, held-out animals, independent annotation |
| C-5 | Per-domain validation of any automated indicator | a domain may leave GREY only with recorded validation for that exact measurement |
| C-6 | Usability study with owners (ten-second test, check-in time) | recorded results |


## Round 11: detection-first identification (P0, in PR #3 by owner instruction)

Implemented: tracking package, one-tap fallback, reliability gate, pose-row gating, evaluation harness, annotation page, evaluation notebook, "Find the animal" expert screen. **Next, blocked on real data:** run the comparison on real recordings (T4), select or reject candidates, then connect the chosen engine to the home dashboard and to movement/posture/activity observations. Hamster-specific landmark models (docs/HAMSTER_LANDMARKS.md) remain later work; reliable segmentation and tracking do not wait for them.
