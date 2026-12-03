# Windows application validation · 3 December 2026

The local SQLite application was built, launched and exercised on Windows. Its isolated Python runtime starts without importing or installing an AI framework. Release entry point: START_PHYTOSIM.bat. The browser and server share the loopback origin on port 8974.

**Executed checks.** Eleven pytest cases passed, including a multi-step account and data-isolation integration test, four component wire contracts and a Windows process/backup/restore round trip. Three Playwright scenarios passed in Microsoft Edge. They visited the authenticated workspace pages, created records, searched for references, exercised mobile navigation, drew a field boundary, uploaded an image, ran a scenario, downloaded a queued PDF and tested the disabled integration center. Automated WCAG checks ran on the authenticated dark dashboard. Browser test fixtures live in their own data directory.

**Source verification.** The bibliography contains 646 indexed references across 13 crops and 114 distinct crop–catalog-label pairs, including healthy categories. Full publications remain at their attributed URLs. The application displays the DINO CVDDM evaluation and DPSM held-site-season comparisons from saved reports. The verification script recalculates both SHA-256 hashes against the original files. The live forecast probe returned 72 hourly records. An isolated mocked outage exercised weather fallback.

**Model readiness.** Version 1.0 input and output schemas are available for CVDDM, MCCE, AKM and DPSM. Default inference returns an unavailable state. The assistant retrieves source references. Scenario trajectories illustrate a declared recurrence with user-chosen parameters. Neither facility produces a model prediction.

**Verification limits.** The Windows/SQLite release is the tested path. PostgreSQL-compatible storage and an optional Dockerfile are supplied. Docker Desktop's Linux engine was unavailable, and a live PostgreSQL server was not present. The phone layout was tested in emulation. Physical camera capture, assistive technology use and a production security review remain unverified. The source catalog reproduces existing citation metadata without independently reviewing the full text of every publication.

See APPLICATION_VALIDATION.json, validation/backend.xml, validation/browser.json, and the desktop and mobile screenshots for the underlying evidence.
