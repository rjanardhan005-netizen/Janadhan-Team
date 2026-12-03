# Database schema

Migration 0001_fieldwork defines the initial schema. SQLAlchemy enforces parent foreign keys, owner indexes, unique account emails, role references and cascading dependent cleanup. An app-level owner check precedes every reference to a parent.

| Relationship | Tables |
|---|---|
| Identity | roles → users → sessions |
| Farm register | users → farms → fields |
| Sampling | fields → soil, environment, irrigation, fertilizer, scans; scans → uploaded_images, symptoms |
| Planning | fields → treatment_plans → treatment_records; fields → prevention_plans, risk_assessments, scenarios → simulation_results |
| Knowledge | crops → diseases and knowledge_documents; documents can be shared seed entries or private imports |
| Notebook | conversations → messages → citations |
| Research | experiments → metrics; datasets and architectures |
| Operations | settings, audit_logs, notifications, model_configurations, reports |

User collections have server-generated IDs, owner, UTC creation time, title, a JSON payload and a foreign key when a parent is required. Payload keys encode measurement units. Sources are supplied explicitly for references and research imports. Report files and normalized images reside in the private data directory, outside the static web root. Exported JSON preserves stored values. CSV flattens the measurement payload.
