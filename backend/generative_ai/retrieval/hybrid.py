"""BM25 + dense (optional) retrieval, RRF, optional cross-encoder reranking."""
import json,math,os,re
from collections import Counter
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from generative_ai.config import ROOT
from generative_ai.guardrails.validation import validate_knowledge

def tokens(text):return re.findall(r'[a-z0-9]+',text.lower())
STOP={'the','a','an','is','it','i','my','to','and','in','of','for','has','have','me','what','how','can','do','was','but','not','with','this','that'}

class Retriever:
    def __init__(self,documents=None):
        self.docs=documents if documents is not None else json.loads((ROOT/'data'/'knowledge.json').read_text())
        validate_knowledge(self.docs)
        self.texts=[d['title']+' '+d['content']+' '+' '.join(d['intents']).replace('_',' ') for d in self.docs]
        self.terms=[Counter(tokens(t)) for t in self.texts]
        self.lengths=np.array([sum(c.values()) for c in self.terms]);self.average=float(self.lengths.mean())
        self.idf={term:math.log(1+(len(self.docs)-sum(term in d for d in self.terms)+.5)/(sum(term in d for d in self.terms)+.5)) for counts in self.terms for term in counts}
        self.vectorizer=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True).fit(self.texts)
        self.vectors=self.vectorizer.transform(self.texts)
        self.encoder=None;self.reranker=None;self.embeddings=None
        dense=os.getenv('SUPPORTIQ_DENSE_MODEL')
        rerank=os.getenv('SUPPORTIQ_RERANK_MODEL')
        if dense:
            from sentence_transformers import SentenceTransformer
            self.encoder=SentenceTransformer(dense)
            self.embeddings=self.encoder.encode(self.texts,normalize_embeddings=True)
        if rerank:
            from sentence_transformers import CrossEncoder
            self.reranker=CrossEncoder(rerank)
    @property
    def mode(self):return 'BM25 + dense + cross-encoder' if self.encoder and self.reranker else 'BM25 + dense' if self.encoder else 'BM25 + TF-IDF (lexical fallback)'
    def search(self,query,k=4,method='hybrid'):
        if not isinstance(query,str) or not query.strip(): return []
        if method not in {'hybrid','bm25','vector'}: raise ValueError('Unknown retrieval method')
        if not isinstance(k,int) or isinstance(k,bool) or not 1<=k<=20: raise ValueError('k must be between 1 and 20')
        query_terms=[t for t in tokens(query) if t not in STOP]
        bm25=np.zeros(len(self.docs))
        for term in query_terms:
            freq=np.array([d.get(term,0) for d in self.terms])
            bm25+=self.idf.get(term,0)*freq*2.5/(freq+1.5*(.25+.75*self.lengths/self.average))
        similarities=(self.embeddings@self.encoder.encode([query],normalize_embeddings=True)[0]) if self.encoder else (self.vectors@self.vectorizer.transform([query]).T).toarray().ravel()
        if method=='bm25':scores=bm25
        elif method=='vector':scores=similarities
        else:
            scores=np.zeros(len(self.docs))
            for channel in [bm25,similarities]:
                for rank,index in enumerate(np.argsort(-channel)):
                    if channel[index]>0:scores[index]+=1/(60+rank+1)
        indices=[int(i) for i in np.argsort(-scores)[:max(k,8)] if bm25[i]>0 or similarities[i]>.2]
        if self.reranker and method=='hybrid' and indices:
            rerank=self.reranker.predict([(query,self.texts[i]) for i in indices])
            indices=[indices[i] for i in np.argsort(-rerank)]
        return [{**self.docs[i],'score':round(float(scores[i]),5),'lexical_score':round(float(bm25[i]),4),'similarity':round(float(similarities[i]),4)} for i in indices[:k]]
