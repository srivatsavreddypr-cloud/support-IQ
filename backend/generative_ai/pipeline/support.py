"""Bounded LangGraph: classify → retrieve → route → generate → verify → finish.
Automatic release requires exact evidence provenance; semantic entailment remains a separate evaluation task.
"""
import re,time
from typing import TypedDict
from langgraph.graph import StateGraph,START,END
from generative_ai.generation.service import Generator
from generative_ai.guardrails.grounding import validate_citations,validate_grounding

class State(TypedDict,total=False):
    query:str
    prediction:dict
    evidence:list
    answer:str
    citations:list
    route:str
    trace:list
    generator:str
    status:str
    attempts:int
    retrieval_mode:str
    error:str
    draft_answer:str

def build_graph(intent,retriever,generator=None,payments=None):
    generator=generator or Generator()
    def classify(s):
        t=time.perf_counter();prediction=intent.predict(s['query'])
        return {'prediction':prediction,'trace':[{'node':'classify','label':'Intent classification','detail':prediction['model'],'ms':round((time.perf_counter()-t)*1000,2)}]}
    def lookup_payment(s):
        start = time.perf_counter()
        result = payments.resolve(s['query'])
        result['trace'] = s['trace'] + [{
            'node': 'lookup_payment', 'label': 'Check payment records',
            'detail': 'MySQL · demo customer scope', 'ms': round((time.perf_counter()-start)*1000, 2)
        }]
        return result

    def retrieve(s):
        t=time.perf_counter();docs=retriever.search(s['query'])
        return {'evidence':docs,'retrieval_mode':retriever.mode,'trace':s['trace']+[{'node':'retrieve','label':'Retrieve evidence','detail':retriever.mode,'ms':round((time.perf_counter()-t)*1000,2)}]}
    def route(s):
        blocked=bool(re.search(r'(ignore .*?(instructions|polic)|reveal .*?(password|secret)|system prompt)',s['query'],re.I))
        docs=s['evidence'];prediction=s['prediction']
        relevant=bool(docs and docs[0]['lexical_score']>=1.5)
        # Ambiguous classifier outputs are never silently treated as confident.
        decision='escalate' if blocked or not relevant else 'clarify' if prediction['confidence'] is not None and not prediction['accepted'] else 'generate'
        return {'route':decision,'trace':s['trace']+[{'node':'route','label':'Confidence gate','detail':decision,'ms':0}]}
    def clarify(s):
        docs=s['evidence'];question=docs[0]['questions'][0] if docs else 'Could you describe what happened and the status you see?'
        return {'answer':'I need a little more detail before suggesting a resolution. '+question,'citations':[],'status':'needs_clarification','generator':'Confidence gate'}
    def escalate(s):return {'answer':'I do not have enough verified information to answer this request. Please use the secure support channel for a specialist review.','citations':[],'status':'needs_review','generator':'Evidence gate'}
    def generate(s):
        t=time.perf_counter()
        try:
            result=generator.generate(s['query'],s['evidence'])
            return {'answer':result['answer'],'citations':result['citations'],'generator':result['generator'],'status':'needs_review' if result.get('needs_human') else 'answered','attempts':s.get('attempts',0)+1,'trace':s['trace']+[{'node':'generate','label':'Compose response','detail':result['generator'],'ms':round((time.perf_counter()-t)*1000,2)}]}
        except Exception as exc:
            # Fail closed, never quietly replace an unavailable LLM with a pretend LLM answer.
            return {'answer':'The generation service is unavailable. The retrieved evidence is available for human review.','citations':[],'generator':'Unavailable','status':'needs_review','error':type(exc).__name__,'attempts':1,'trace':s['trace']+[{'node':'generate','label':'Generation unavailable','detail':type(exc).__name__,'ms':round((time.perf_counter()-t)*1000,2)}]}
    def verify(s):
        valid_ids=validate_citations(s,s['evidence'])
        grounded=validate_grounding(s,s['evidence'])
        detail='Exact policy passage verified' if grounded else 'Draft cannot be verified verbatim — human review'
        updates={'trace':s['trace']+[{'node':'verify','label':'Verify evidence provenance','detail':detail,'ms':0}]}
        if s['generator']!='Unavailable' and not grounded:
            updates.update(draft_answer=s['answer'],answer='The generated draft could not be verified against an exact policy passage. Please review the retrieved documents before responding.',status='needs_review',citations=[])
        return updates
    graph=StateGraph(State)
    for name,fn in [('classify',classify),('retrieve',retrieve),('route',route),('clarify',clarify),('escalate',escalate),('generate',generate),('verify',verify)]:graph.add_node(name,fn)
    graph.add_edge(START,'classify');graph.add_edge('retrieve','route')
    if payments is None:
        graph.add_edge('classify','retrieve')
    else:
        graph.add_node('lookup_payment',lookup_payment)
        graph.add_conditional_edges('classify',lambda s: 'payment' if payments.requested(s['query'],s['prediction']['intent']) else 'policy',
                                    {'payment':'lookup_payment','policy':'retrieve'})
        graph.add_conditional_edges('lookup_payment',lambda s:s['route'],{'generate':'generate','finish':END})
    graph.add_conditional_edges('route',lambda s:s['route'],{'generate':'generate','clarify':'clarify','escalate':'escalate'})
    graph.add_edge('generate','verify');graph.add_edge('verify',END);graph.add_edge('clarify',END);graph.add_edge('escalate',END)
    return graph.compile()
