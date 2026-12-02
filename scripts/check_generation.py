"""Actual end-to-end local generation smoke check; not a quality benchmark."""
import json,sys,time
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'backend'))
import torch
torch.set_num_threads(4)
from supportiq.intent import IntentService
from supportiq.retrieval import Retriever
from supportiq.generation import Generator
from supportiq.workflow import build_graph
r=Retriever();g=Generator();graph=build_graph(IntentService(),r,g)
results=[]
for query in ['I was charged twice by the same merchant','My transfer says complete but the recipient has not received it']:
    start=time.perf_counter();result=graph.invoke({'query':query,'trace':[],'attempts':0});result['elapsed_seconds']=time.perf_counter()-start;results.append(result);print(json.dumps(result,indent=2),flush=True)
(root/'reports'/'generation-smoke.json').write_text(json.dumps({'kind':'Local generation smoke check','model':'Qwen/Qwen2.5-0.5B-Instruct','independent_benchmark':False,'results':results},indent=2))
