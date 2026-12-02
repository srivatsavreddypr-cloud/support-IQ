import json,sqlite3,uuid
from contextlib import contextmanager
from datetime import datetime,timezone
from .config import DB_PATH

def now():return datetime.now(timezone.utc).isoformat()

class Store:
    def __init__(self,path=DB_PATH):
        self.path=path;path.parent.mkdir(parents=True,exist_ok=True)
        with self.connect() as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.execute('CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS messages (id TEXT PRIMARY KEY, session_id TEXT NOT NULL, query TEXT NOT NULL, result TEXT NOT NULL, created_at TEXT NOT NULL, feedback INTEGER)')
            db.execute('CREATE TABLE IF NOT EXISTS reviews (id TEXT PRIMARY KEY, message_id TEXT NOT NULL, state TEXT NOT NULL, note TEXT NOT NULL DEFAULT "", created_at TEXT NOT NULL)')
    @contextmanager
    def connect(self):
        db=sqlite3.connect(self.path);db.row_factory=sqlite3.Row
        try:yield db;db.commit()
        finally:db.close()
    def sessions(self):
        with self.connect() as db:return [dict(r) for r in db.execute('SELECT * FROM sessions ORDER BY created_at DESC LIMIT 100')]
    def messages(self,session_id):
        with self.connect() as db:
            return [{**dict(r),'result':json.loads(r['result'])} for r in db.execute('SELECT * FROM messages WHERE session_id=? ORDER BY created_at',(session_id,))]
    def exists(self,session_id):
        with self.connect() as db:return db.execute('SELECT 1 FROM sessions WHERE id=?',(session_id,)).fetchone() is not None
    def save(self,session_id,query,result):
        session_id=session_id or str(uuid.uuid4());mid=str(uuid.uuid4());stamp=now()
        with self.connect() as db:
            db.execute('INSERT OR IGNORE INTO sessions VALUES (?,?,?)',(session_id,query[:70],stamp))
            db.execute('INSERT INTO messages VALUES (?,?,?,?,?,NULL)',(mid,session_id,query,json.dumps(result),stamp))
            if result['status']=='needs_review':db.execute('INSERT INTO reviews VALUES (?,?,?, ?,?)',(str(uuid.uuid4()),mid,'open','',stamp))
        return session_id,mid
    def review_list(self):
        with self.connect() as db:
            return [{**dict(r),'result':json.loads(r['result'])} for r in db.execute('SELECT r.*,m.query,m.result FROM reviews r JOIN messages m ON r.message_id=m.id ORDER BY r.created_at DESC')]
    def update_review(self,rid,state,note):
        with self.connect() as db:return db.execute('UPDATE reviews SET state=?,note=? WHERE id=?',(state,note,rid)).rowcount>0
    def feedback(self,mid,value):
        with self.connect() as db:return db.execute('UPDATE messages SET feedback=? WHERE id=?',(value,mid)).rowcount>0
    def stats(self):
        with self.connect() as db:
            count=db.execute('SELECT COUNT(*) FROM messages').fetchone()[0];reviews=db.execute('SELECT COUNT(*) FROM reviews WHERE state="open"').fetchone()[0]
        return {'messages':count,'open_reviews':reviews}
