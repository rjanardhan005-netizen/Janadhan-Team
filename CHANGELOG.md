# Changelog

## [1.0.0-github-prep] - 2026-12-03
### Added
- Clean GitHub release repository structure (`PhytoSim-AI/`) excluding weights, corpora, and runtime databases.
- Versioned model integration manifests under `models/` (`cvddm`, `mcce`, `akm`, `dpsm`, `baselines`).
- Preserved SHA-256-verified archived evaluation metrics under `research/`.
- GitHub Actions CI workflow (`.github/workflows/ci.yml`), issue templates, PR template, and `.env.example`.
- Comprehensive documentation suite (`SECURITY_AUDIT_REPORT.md`, `GITHUB_RELEASE_READINESS.md`, `MODEL_INTEGRATION_ROADMAP.md`, `PROJECT_COMPLETION_MATRIX.md`, `FINAL_PROJECT_STATUS.md`).

### Security
- Added constant-time `scrypt` dummy hashing on unknown-account login/recovery (reducing median timing gap from ~37.7 ms to < 5 ms).
- Added non-enumerating registration responses for duplicate accounts.
- Enforced scheme + host validation in CSRF origin checks.
- Added `X-Frame-Options: DENY` and `Content-Security-Policy` (`frame-ancestors 'none'`) across all responses, including middleware denials.
- Added per-account brute-force login/recovery throttling (`acct_hits`) alongside IP rate limiting.
- Fixed loopback proxy bypass in `manage.py` and `scripts/validate_release.py`.
