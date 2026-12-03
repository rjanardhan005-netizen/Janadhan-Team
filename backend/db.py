"""Relational store. All tenant records have an owner; relationships cascade only inside that owner's tree."""
import os,uuid
from pathlib import Path
from datetime import datetime,timezone
from sqlalchemy import MetaData,Table,Column,String,Text,Integer,ForeignKey,JSON,UniqueConstraint,create_engine,event,select,insert
from sqlalchemy.orm import Session
ROOT=Path(__file__).resolve().parents[1]
DATA=Path(os.getenv("PHYTO_DATA_DIR",ROOT/"var")).resolve()
DATA.mkdir(parents=True,exist_ok=True)
URL=os.getenv("DATABASE_URL") or (f"sqlite:///{(DATA/'fieldwork.sqlite').as_posix()}")
engine=create_engine(URL,connect_args={"check_same_thread":False,"timeout":15} if URL.startswith("sqlite") else {},pool_pre_ping=True)
if engine.dialect.name=="sqlite":
    @event.listens_for(engine,"connect")
    def configure(c,_):
        c.execute("PRAGMA foreign_keys=ON");c.execute("PRAGMA busy_timeout=15000")
meta=MetaData()
def uid():return uuid.uuid4().hex
def now():return datetime.now(timezone.utc).isoformat(timespec="seconds")
def pk():return Column("id",String(40),primary_key=True,default=uid)
def ts():return Column("created",String(40),default=now,nullable=False,index=True)
roles=Table("roles",meta,Column("name",String(20),primary_key=True))
users=Table("users",meta,pk(),Column("email",String(254),unique=True,nullable=False),Column("name",String(100),nullable=False),Column("password",Text,nullable=False),Column("recovery",Text,nullable=False),Column("role",ForeignKey("roles.name"),nullable=False),ts())
def owner():return Column("owner",ForeignKey("users.id",ondelete="CASCADE"),index=True,nullable=False)
sessions=Table("sessions",meta,Column("token",String(64),primary_key=True),owner(),Column("expires",Integer,nullable=False))
crops=Table("crops",meta,Column("name",String(40),primary_key=True))
diseases=Table("diseases",meta,pk(),Column("crop",ForeignKey("crops.name"),nullable=False),Column("name",String(180),nullable=False),UniqueConstraint("crop","name"))
docs=Table("knowledge_documents",meta,pk(),Column("owner",ForeignKey("users.id",ondelete="CASCADE"),index=True),Column("title",Text,nullable=False),Column("crop",ForeignKey("crops.name")),Column("disease",String(180)),Column("topic",String(100)),Column("body",Text,nullable=False),Column("source",Text,nullable=False),Column("url",Text),Column("publication",Text),Column("license",Text),ts())
# Every named parent is checked against the requesting user before inserts and updates.
parents={"farms":None,"fields":"farms","soil":"fields","environment":"fields","scans":"fields","treatment_plans":"fields","treatment_records":"treatment_plans","prevention_plans":"fields","irrigation":"fields","fertilizer":"fields","risk_assessments":"fields","scenarios":"fields","simulation_results":"scenarios","experiments":None,"metrics":"experiments","datasets":None,"architectures":None,"conversations":None,"messages":"conversations","citations":"messages","notifications":None,"model_configurations":None,"reports":None,"settings":None,"symptoms":"scans","uploaded_images":"scans","audit_logs":None}
records={}
for kind,parent in parents.items():
    fields=[pk(),owner(),Column("title",String(220),nullable=False,index=True),Column("payload",JSON,nullable=False,default=dict),ts()]
    if parent:fields.append(Column("parent_id",ForeignKey(parent+".id",ondelete="CASCADE"),index=True,nullable=False))
    records[kind]=Table(kind,meta,*fields)
def add(db,kind,user,title,payload,parent=None):
    vals=dict(id=uid(),owner=user,title=title,payload=payload,created=now())
    if parents[kind]:vals["parent_id"]=parent
    db.execute(records[kind].insert().values(**vals));return vals
def session():
    with Session(engine) as db:
        try:yield db;db.commit()
        except BaseException:db.rollback();raise

