# Architecture

The Next.js App Router exports self-contained HTML, JavaScript and Tailwind-derived styles to `out`. FastAPI serves these files and the JSON API from the same origin. The browser stores its theme locally and uses an HttpOnly cookie for account state. All user records are persisted server-side.

`backend/main.py` contains account, collection, image, weather, chat and integration routes. `services.py` contains CPU image normalization, validation, numerical scenarios, database retrieval and exports. `extra.py` imports research results and serves type contracts. `reports.py` polls a durable report queue. The supported local deployment is one application process. Downloads finish independently of the browser tab after a report job is submitted.

`backend/db.py` defines SQLAlchemy metadata and request transactions. Migrations run before requests are accepted. SQLite uses foreign keys and FTS5 triggers. PostgreSQL uses a GIN text index. `backend/contracts.py` and `gateway.py` isolate model calls. The UI never opens a model path or executes a model.

The source inventory in `resources/inventory.json` is the output of read-only recursive enumeration by project directory and extension, excluding build and environment caches. The parent repository contains the legacy Streamlit app in app/, training and data utilities in scripts/, research implementations in src/, manifests and processed images in data/, weights in models/ and runs/, experiment reports in reports/ and experiments/, and separate DiscoveryLab and Frameforge applications. The Windows application can be copied without these trees. Re-running scripts/collect.py is a developer-only source snapshot refresh.
