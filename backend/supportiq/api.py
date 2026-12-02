from contextlib import asynccontextmanager
import hmac,json,os,time
from pathlib import Path
from typing import Literal
from fastapi import FastAPI,HTTPException,Request,Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse,StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,Field
from .config import ROOT
from .intent import IntentService
from .payments import PaymentLookup, ORDER_REFERENCE
from .retrieval import Retriever
from .generation import Generator
from .workflow import build_graph
from .store import Store
from .evaluation import run_retrieval_eval

@asynccontextmanager
async def lifespan(app):
    app.state.intent=IntentService();app.state.retriever=Retriever();app.state.generator=Generator();app.state.store=Store()
    app.state.payments=PaymentLookup()
    app.state.graph=build_graph(app.state.intent,app.state.retriever,app.state.generator,app.state.payments)
    yield

app=FastAPI(title='SupportIQ',version='1.0.0',description='Intent intelligence, retrieval evaluation, and evidence-grounded support.',lifespan=lifespan)
app.add_middleware(CORSMiddleware,allow_origins=os.getenv('SUPPORTIQ_CORS_ORIGINS','http://localhost:5173,http://127.0.0.1:5173').split(','),allow_methods=['GET','POST','PATCH'],allow_headers=['Content-Type','Authorization'])

def auth(request:Request):
    expected=os.getenv('SUPPORTIQ_API_TOKEN')
    if expected and not hmac.compare_digest(request.headers.get('authorization',''),'Bearer '+expected):raise HTTPException(401,'Invalid API token')

class ChatRequest(BaseModel):
    message:str=Field(min_length=3,max_length=3000)
    session_id:str|None=Field(default=None,max_length=64,pattern=r'^[a-zA-Z0-9-]+$')
class ReviewRequest(BaseModel):
    state:Literal['open','resolved']
    note:str=Field(default='',max_length=2000)
class FeedbackRequest(BaseModel):value:Literal[-1,1]

def reports():
    classical=ROOT/'reports'/'classical.json'
    result=json.loads(classical.read_text()) if classical.exists() else {'runs':[],'winner':None,'dataset':'BANKING77','test_samples':0,'confusions':[]}
    result['runs']+= [json.loads(p.read_text()) for p in sorted((ROOT/'reports').glob('*.json')) if p.name not in ['classical.json','rag.json','verification.json'] and 'family' in json.loads(p.read_text())]
    return result

@app.get('/api/health')
def health():return {'status':'ok','version':'1.0.0'}
@app.get('/api/genai/diagnostics', dependencies=[Depends(auth)])
def genai_diagnostics(request: Request):
    generator = request.app.state.generator
    cfg = generator.config
    return {'provider': generator.mode, 'retrieval': request.app.state.retriever.mode,
            'knowledge_documents': len(request.app.state.retriever.docs),
            'max_evidence_documents': cfg.max_documents, 'max_evidence_chars': cfg.max_evidence_chars,
            'timeout_seconds': cfg.timeout_seconds, 'automatic_release': 'exact cited passage only',
            'provider_connectivity': 'not checked',
            'features': ['hybrid retrieval', 'bounded evidence', 'strict response schema', 'citation verification', 'human review']}

@app.get('/api/config',dependencies=[Depends(auth)])
def config(request:Request):
    a=request.app.state
    return {'mode':'live','payments_enabled':a.payments.enabled,'classifier_loaded':a.intent.artifact is not None,'generator':a.generator.mode,'retrieval':a.retriever.mode,'knowledge_documents':len(a.retriever.docs),'policy_domain':'Fictional Northstar service','authentication':'bearer' if os.getenv('SUPPORTIQ_API_TOKEN') else 'local development'}
@app.get('/api/models',dependencies=[Depends(auth)])
def models():return reports()
@app.get('/api/knowledge',dependencies=[Depends(auth)])
def knowledge(request:Request):return request.app.state.retriever.docs
@app.get('/api/stats',dependencies=[Depends(auth)])
def stats(request:Request):return request.app.state.store.stats()
@app.get('/api/sessions',dependencies=[Depends(auth)])
def sessions(request:Request):return request.app.state.store.sessions()
@app.get('/api/sessions/{sid}',dependencies=[Depends(auth)])
def session(sid:str,request:Request):
    if not request.app.state.store.exists(sid):raise HTTPException(404,'Session not found')
    return request.app.state.store.messages(sid)
@app.post('/api/chat',dependencies=[Depends(auth)])
def chat(body:ChatRequest,request:Request):
    state=request.app.state;query=body.message.strip()
    if len(query)<3:raise HTTPException(422,'Please enter a meaningful message')
    if body.session_id and not state.store.exists(body.session_id):raise HTTPException(404,'Session not found')
    history=state.store.messages(body.session_id) if body.session_id else []
    context_query=query
    if history and history[-1]['result']['status']=='needs_clarification' and not ORDER_REFERENCE.search(query):
        context_query=history[-1]['query']+'\nAdditional detail: '+query
    begin=time.perf_counter();result=state.graph.invoke({'query':context_query,'trace':[],'attempts':0})
    result['latency_ms']=round((time.perf_counter()-begin)*1000,2)
    sid,mid=state.store.save(body.session_id,query,result)
    return {**result,'session_id':sid,'message_id':mid}
@app.get('/api/reviews',dependencies=[Depends(auth)])
def reviews(request:Request):return request.app.state.store.review_list()
@app.patch('/api/reviews/{rid}',dependencies=[Depends(auth)])
def review(rid:str,body:ReviewRequest,request:Request):
    if not request.app.state.store.update_review(rid,body.state,body.note):raise HTTPException(404,'Review not found')
    return {'status':'saved'}
@app.post('/api/messages/{mid}/feedback',dependencies=[Depends(auth)])
def feedback(mid:str,body:FeedbackRequest,request:Request):
    if not request.app.state.store.feedback(mid,body.value):raise HTTPException(404,'Message not found')
    return {'status':'saved'}
@app.post('/api/evaluate',dependencies=[Depends(auth)])
def evaluate(request:Request):return run_retrieval_eval(request.app.state.retriever)
@app.get('/api/evaluations',dependencies=[Depends(auth)])
def evaluations():
    path=ROOT/'reports'/'rag.json'
    return json.loads(path.read_text()) if path.exists() else None

# One-command same-origin deployment after the frontend build.
DIST=ROOT/'frontend'/'dist'
if DIST.exists():
    app.mount('/assets',StaticFiles(directory=DIST/'assets'),name='assets')
    @app.get('/')
    def index():return FileResponse(DIST/'index.html')
    @app.get('/snapshot.json')
    def snapshot():return FileResponse(DIST/'snapshot.json')
