# Windows deployment

Use Python 3.11 x64, Node.js 24 and npm. Run SETUP_PHYTOSIM.bat in this folder to install pinned Windows Python and npm dependencies, build all frontend routes, and apply migrations. Installation needs internet or an existing populated package cache. Normal startup needs only the prepared .venv, exported out/ and bundled resources. No research virtual environment is reused.

- START_PHYTOSIM.bat starts the service, confirms its health and opens the dashboard. Re-running it recognizes the owned process.
- STOP_PHYTOSIM.bat stops the service identified by its PID, process creation time, working directory and command line.
- UPDATE_PHYTOSIM.bat stops the app, backs it up, installs the supplied release dependencies, rebuilds and starts it. Supply reviewed source updates before invoking it.
- BACKUP_PHYTOSIM.bat creates a SHA-256 indexed archive in backups/. Stop the application first for a consistent database and asset snapshot.
- RESTORE_PHYTOSIM.bat "path\to\backup.zip" validates the archive and database. The previous data directory is retained beside the restored one.

To designate an already registered administrator, run **.venv\Scripts\python.exe manage.py admin person@example.org** locally. To use another data location, set PHYTO_DATA_DIR before launch. PHYTO_PORT defaults to 8974. Use a single process for the persistent report worker. For PostgreSQL set DATABASE_URL to a psycopg SQLAlchemy URL via the process environment and use native database backups in addition to filesystem backups.

Optional container deployment: build with **docker build -t phytosim-fieldwork .** and run **docker run --rm -p 127.0.0.1:8974:8974 -v phyto-data:/srv/fieldwork/var phytosim-fieldwork**. Local Windows execution is the validated deployment path. Runtime dependencies exclude model frameworks.
