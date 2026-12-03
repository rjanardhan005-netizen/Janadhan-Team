# Security Audit Report — PhytoSim AI

**Audit Date:** 2026-12-03
**Scope:** `backend/main.py`, `backend/db.py`, `backend/services.py`, `backend/gateway.py`, `backend/extra.py`, `backend/reports.py`, `backend/aggregates.py`, `manage.py`
**Verification Harness:** `scripts/security_audit.py` (21 control groups, 66 assertions on isolated disposable SQLite + in-process ASGI)

## Executive Summary

Initial execution of `scripts/security_audit.py` identified **5 failing assertions** across 4 control groups (Groups 12, 13, 14, and 17), plus the absence of per-account login brute-force throttling. All 5 failures and per-account throttling were remediated in `backend/main.py` and verified cleanly (**21 control groups, 66 assertions, 0 failed**).

## Findings & Remediation Status

| ID | Control Area | Initial Status | Remediation Implemented | Verified Result |
|---|---|---|---|---|
| SEC-01 | Account Enumeration on Registration | **FAILED** (`409` vs `200`) | Duplicate registration runs `scrypt` and returns identical `200 {"recovery_key": <decoy>}` without modifying the existing account or issuing a session cookie. | **PASS** (Control 12) |
| SEC-02 | Login Timing Oracle (`scrypt`) | **FAILED** (`37.742 ms` median gap) | Precomputed `DUMMY_SALT` / `DUMMY_HASH`; unknown-email login and recovery execute full `scrypt` + `hmac.compare_digest`. | **PASS** (`< 5 ms` median gap, Control 13) |
| SEC-03 | Cross-Scheme Origin Bypass | **FAILED** (`https://localhost` -> `200`) | Middleware `guard` now validates both `parsed.scheme == expected_scheme` and `parsed.netloc == host` on non-GET/HEAD writes. | **PASS** (`403` rejected, Control 14) |
| SEC-04 | Clickjacking & CSP Headers | **FAILED** (`CSP: None`, `XFO: None`) | Added `X-Frame-Options: DENY` and strict `Content-Security-Policy` (`frame-ancestors 'none'; base-uri 'self'; form-action 'self'`). | **PASS** (Control 17) |
| SEC-05 | Missing Headers on Middleware Denials | **FAILED** (403/411/413/429 omitted headers) | Centralized `add_headers(res, path)` applied to all responses including early middleware denials. | **PASS** (Control 17) |
| SEC-06 | Per-Account Brute-Force Throttling | **MISSING** (IP-only `hits`) | Added `acct_hits[email]` tracking failed login/recovery attempts per account (15 attempts / 60s -> `429`), cleared on valid auth. | **PASS** (Control 21) |
| SEC-07 | Parameterized SQL & Upload/EXIF Safety | **PASS** | SQLAlchemy bound parameters verified (`before_cursor_execute` listener); Pillow re-encodes uploads as JPEG stripping EXIF; 10 MiB limit enforced. | **PASS** (Controls 15–16) |
| SEC-08 | Session Expiration, Logout & Recovery Rotation | **PASS** | 24-hour server-side SHA-256 session tokens, logout deletion, recovery revokes all sessions & rotates single-use recovery key. | **PASS** (Controls 07–10) |
| SEC-09 | Multi-Tenant Ownership, Admin & Gateway Auth | **PASS** | Parent-child ownership enforced; `/api/admin` role-checked; `/api/gateway` validates scan ownership and returns disabled status. | **PASS** (Controls 01–06, 18–20) |

## Residual Risk & Deployment Trust Boundary
- **Local Filesystem Boundary:** `var/` (SQLite database, uploaded JPEGs) and `backups/` are unencrypted at rest by the application; rely on OS user permissions and disk encryption (e.g., BitLocker/LUKS).
- **In-Memory Rate Limiter:** `hits` and `acct_hits` are process-local in-memory deques (sufficient for single-process local deployment; multi-worker production deployments should place rate limiting in a reverse proxy or Redis).
- **Penetration Testing:** Automated security regression checks pass (`66/66`), but no external human penetration test has been performed.
