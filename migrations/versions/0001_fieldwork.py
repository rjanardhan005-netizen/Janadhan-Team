from alembic import op
from backend.db import meta
revision="0001_fieldwork"
down_revision=None
def upgrade():
    c=op.get_bind();meta.create_all(c)
    c.exec_driver_sql("INSERT INTO roles (name) VALUES ('researcher'),('admin')")
    if c.dialect.name=="sqlite":
        c.exec_driver_sql("CREATE VIRTUAL TABLE knowledge_fts USING fts5(id UNINDEXED,title,body,crop,disease)")
        c.exec_driver_sql("CREATE TRIGGER knowledge_insert AFTER INSERT ON knowledge_documents BEGIN INSERT INTO knowledge_fts VALUES(new.id,new.title,new.body,new.crop,new.disease); END")
        c.exec_driver_sql("CREATE TRIGGER knowledge_delete AFTER DELETE ON knowledge_documents BEGIN DELETE FROM knowledge_fts WHERE id=old.id; END")
        c.exec_driver_sql("CREATE TRIGGER knowledge_update AFTER UPDATE ON knowledge_documents BEGIN DELETE FROM knowledge_fts WHERE id=old.id; INSERT INTO knowledge_fts VALUES(new.id,new.title,new.body,new.crop,new.disease); END")
    else:
        c.exec_driver_sql("CREATE INDEX knowledge_text_search ON knowledge_documents USING gin(to_tsvector('english',title || ' ' || body))")
def downgrade():
    c=op.get_bind()
    if c.dialect.name=="sqlite":c.exec_driver_sql("DROP TABLE IF EXISTS knowledge_fts")
    meta.drop_all(c)
