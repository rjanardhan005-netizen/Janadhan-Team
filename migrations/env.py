from alembic import context
from backend.db import engine,meta
with engine.begin() as connection:
    context.configure(connection=connection,target_metadata=meta)
    context.run_migrations()
