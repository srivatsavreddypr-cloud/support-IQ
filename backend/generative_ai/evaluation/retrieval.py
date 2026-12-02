import json,time
from generative_ai.config import ROOT

def run_retrieval_eval(retriever):
    cases=json.loads((ROOT/'data'/'rag_eval.json').read_text())
    results=[]
    for method in ['bm25','vector','hybrid']:
        rows=[]
        for case in cases:
            t=time.perf_counter();docs=retriever.search(case['query'],k=4,method=method);ids=[d['id'] for d in docs];expected=case['expected_document']
            rank=ids.index(expected)+1 if expected in ids else None
            rows.append({**case,'retrieved':ids,'rank':rank,'latency_ms':round((time.perf_counter()-t)*1000,2)})
        scored=[r for r in rows if r['expected_document']]
        results.append({'method':method,'recall_at_4':sum(r['rank'] is not None for r in scored)/len(scored),'mrr':sum(1/r['rank'] if r['rank'] else 0 for r in scored)/len(scored),'cases':rows})
    return {'kind':'Retrieval smoke evaluation','independent_benchmark':False,'note':'Author-written fixtures over 12 fictional policy documents. These scores are smoke checks, not a generalization or answer-quality claim.','retrieval_mode':retriever.mode,'results':results}
