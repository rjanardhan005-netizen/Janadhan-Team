# Application feature tracker

| Area | Implemented | Verification |
|---|---|---|
| Welcome and accounts | Landing, registration, sign-in, recovery, dashboard, settings | Browser registration and session. API reset and invalidation |
| Farm and fields | Farm, field, crop and planting records, polygon geometry, irrigation and fertilizer entries | Browser field creation and offline polygon drawing. API ownership enforcement |
| Observation | Multi-image upload, file/camera intake, resize, crop, EXIF orientation, brightness, edge variation, deduplication, scan history, diagnosis and severity availability | Browser image intake, API duplicate and invalid-file tests |
| Soil and environment | Units, numeric ranges, CSV ingestion, field history, forecasts, archive service and offline fallback | Atomic import rollback, measured live forecast, mocked offline/cache paths |
| Planning | Manual risk observations, treatment planning and records, prevention plans, illustrative simulator with event timing and two trajectories | Deterministic simulation and saved results; browser scenario chart |
| Library and notebook | Crop and disease indexes, searchable citations, private imports, attachments, search history, edit, rename, export, repeat and abort controls | Browser search, API ownership and editing. Bundled catalog is bibliographic metadata |
| Integration | Four independent input/output schemas, provider configuration, endpoint health checks, typed disabled status | Four contract tests, invalid mask test and disabled-provider test |
| Research | Experiment, architecture and dataset registers, objectives, metric import, CVDDM tracks, archived DPSM baseline comparisons and imported confusion matrices | Source hashes, actual saved values, valid and invalid matrix import tests |
| Reporting | Farm summaries, soil, environment, scans, treatments, scenarios, research and diagnostics. Immediate and queued exports | CSV, PDF, JSON, queue completion and download |
| Administration | Restricted account inventory, audit events, personal notifications and settings, diagnostics, help | Cross-account access, role denial and route checks |
| Deployment | Six Windows scripts, separate runtime, single-process startup, private storage, backup checksum verification and restore | Temporary Windows start twice, stop, backup and restore cycle |
| Interface | Desktop and mobile navigation, search shortcut, themes, loading and empty states | Edge desktop and 390-pixel mobile emulation, dashboard WCAG A/AA automated checks |

The crop map uses recorded geometry and operates offline. Weather reports export field observations from the environment register. Weather-service results retain their separate provenance in the location cache. A report of actual disease or causal risk requires a connected validated model.
