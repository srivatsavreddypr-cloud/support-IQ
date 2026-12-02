"""Publish measured reports + clearly labeled replay fixtures. No credentials or chats."""
import json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'backend'))
from supportiq.intent import IntentService
from supportiq.retrieval import Retriever
from supportiq.workflow import build_graph
from supportiq.generation import Generator
from supportiq.evaluation import run_retrieval_eval
from supportiq.api import reports
retriever=Retriever();graph=build_graph(IntentService(),retriever,Generator())
queries=['My transfer says complete but the recipient has not received it','I was charged twice by the same merchant','I lost my card and need to freeze it','The merchant refunded me but the refund has not appeared','What is the weather in Tokyo?']
replays=[]
for query in queries:
    result=graph.invoke({'query':query,'trace':[],'attempts':0});replays.append({'query':query,'result':result})
evaluation=run_retrieval_eval(retriever)
(root/'reports'/'rag.json').write_text(json.dumps(evaluation,indent=2))
snapshot={'mode':'snapshot','knowledge':retriever.docs,'models':reports(),'evaluation':evaluation,'replays':replays,'config':{'mode':'snapshot','generator':Generator().mode,'retrieval':retriever.mode,'knowledge_documents':len(retriever.docs),'classifier_loaded':bool(graph)}}
(root/'frontend'/'public').mkdir(exist_ok=True)
(root/'frontend'/'public'/'snapshot.json').write_text(json.dumps(snapshot))
print('Exported',len(replays),'actual pipeline replays; no user data.')
