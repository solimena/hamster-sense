# Contributor instructions

Read docs/SPECIFICATION.md, docs/ARCHITECTURE.md, docs/VALIDATION.md and docs/ROADMAP.md before implementation. Start with HS-001 only. English code, tests and documentation. Work in a feature branch from updated main; open a PR with tests, reproducible commands, known limitations and actual results. Never merge automatically.

- Keep scientific models behind adapters; do not invent APIs, confidence values, measurements or test outcomes. Verify upstream package versions and licenses, pin tested dependencies, and record model identifier/revision.
- Do not commit real animal/home videos, private annotations, model weights or generated results. No network upload of video by default; Colab execution requires user-selected uploads.
- No clinical diagnosis, health score, pain score or healthy/normal claim. Missing/occluded data are unknown, not inactivity. No extrapolated metrics from unsupported views.
- CPU CI must run deterministic synthetic tests without GPU, model downloads, internet or user recordings. Separate real inference smoke test and human review; report not run when unavailable.
- Minimize scope, avoid large refactors, keep provenance and uncertainty in all outputs. Do not modify requirements without documenting the rationale in the PR.
