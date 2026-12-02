"""Local generation adapters. Evidence extraction is explicitly a fallback, not an LLM."""
import json,os,threading
import httpx
from generative_ai.config import GenerationConfig
from generative_ai.prompts.support import SYSTEM
from generative_ai.generation.constraints import TokenTrie
from generative_ai.guardrails.validation import prepare_evidence, parse_response


class Generator:
    def __init__(self, config=None):
        self.config=config or GenerationConfig.from_env()
        self.mode=self.config.provider;self.local=None;self.lock=threading.Lock()
    def generate(self,query,docs):
        with self.lock:
            return self._generate(query,docs)

    def _generate(self,query,docs):
        if not isinstance(query,str) or not query.strip() or len(query)>self.config.max_query_chars:
            raise ValueError('Invalid or oversized generation query')
        docs=prepare_evidence(docs,self.config.max_documents,self.config.max_evidence_chars)
        if not docs:
            return {'answer':'No verified evidence is available. Please request a specialist review.','citations':[],'needs_human':True,'generator':'Evidence gate'}
        if self.mode=='extractive':
            return {'answer':docs[0]['content'],'citations':[docs[0]['id']],'needs_human':False,'generator':'Evidence extraction · no LLM'}
        prompt=json.dumps({'question':query,'evidence':[{'id':d['id'],'text':d['content']} for d in docs]})
        if self.mode=='ollama':
            with httpx.Client(timeout=self.config.timeout_seconds) as client:
                response=client.post(self.config.ollama_url.rstrip('/')+'/api/chat',json={'model':self.config.ollama_model,'messages':[{'role':'system','content':SYSTEM},{'role':'user','content':prompt}],'stream':False,'format':'json','options':{'temperature':0}})
                response.raise_for_status();content=response.json()['message']['content']
        elif self.mode=='transformers':
            from transformers import AutoTokenizer,AutoModelForCausalLM
            import torch
            if self.local is None:
                name=self.config.transformer_model
                tokenizer=AutoTokenizer.from_pretrained(name);model=AutoModelForCausalLM.from_pretrained(name);model.eval();self.local=(tokenizer,model)
            tokenizer,model=self.local
            inp=tokenizer.apply_chat_template([{'role':'system','content':SYSTEM},{'role':'user','content':prompt}],tokenize=True,add_generation_prompt=True,return_tensors='pt',return_dict=True)
            constrained=os.getenv('SUPPORTIQ_CONSTRAIN_GENERATION','1')=='1'
            options={}
            maximum=300
            if constrained:
                # A token trie limits completion to supported, schema-valid policy responses.
                # The language model selects among evidence passages; it cannot invent prose.
                candidates=[tokenizer.encode(json.dumps({'answer':d['content'],'citations':[d['id']],'needs_human':False}),add_special_tokens=False)+[tokenizer.eos_token_id] for d in docs]
                prompt_length=inp['input_ids'].shape[1]
                trie=TokenTrie(candidates,tokenizer.eos_token_id)
                options['prefix_allowed_tokens_fn']=lambda batch_id,ids:trie.allowed(ids[prompt_length:].tolist())
                maximum=max(map(len,candidates))+1
            with torch.inference_mode():out=model.generate(**inp,max_new_tokens=maximum,do_sample=False,pad_token_id=tokenizer.eos_token_id,**options)
            content=tokenizer.decode(out[0,inp['input_ids'].shape[1]:],skip_special_tokens=True)
        else:raise ValueError('Unknown SUPPORTIQ_GENERATOR')
        result=parse_response(content)
        result['generator']=self.mode+(' · evidence-constrained' if self.mode=='transformers' and os.getenv('SUPPORTIQ_CONSTRAIN_GENERATION','1')=='1' else '');return result
