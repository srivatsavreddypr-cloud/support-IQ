"""Strict structured-output validation and bounded, whole-document context."""
import json
import re

def parse_response(content):
    if not isinstance(content, str) or len(content) > 120000:
        raise ValueError('Invalid generator output size')
    content = re.sub(r'^```(?:json)?\s*|\s*```$', '', content.strip())
    result = json.loads(content)
    if not isinstance(result, dict):
        raise ValueError('Generator response must be an object')
    if not isinstance(result.get('answer'), str) or not result['answer'].strip():
        raise ValueError('Generator answer must be a nonempty string')
    if type(result.get('needs_human')) is not bool:
        raise ValueError('needs_human must be a boolean')
    citations = result.get('citations')
    if not isinstance(citations, list) or len(citations) > 20 or any(not isinstance(c,str) or not c for c in citations):
        raise ValueError('Invalid citations')
    if len(citations) != len(set(citations)):
        raise ValueError('Duplicate citations')
    if not result['needs_human'] and not citations:
        raise ValueError('Automatic answers require citations')
    return {k: result[k] for k in ('answer','citations','needs_human')}


def prepare_evidence(docs, max_documents, max_chars):
    selected, seen, size = [], set(), 0
    for doc in docs:
        if not isinstance(doc,dict) or not isinstance(doc.get('id'),str) or not doc['id'] or not isinstance(doc.get('content'),str) or not doc['content'].strip():
            raise ValueError('Invalid evidence document')
        if doc['id'] in seen:
            raise ValueError('Duplicate evidence ID')
        seen.add(doc['id'])
        cost = len(doc['content']) + len(doc['id'])
        if len(selected) < max_documents and size + cost <= max_chars:
            selected.append(doc)
            size += cost
    return selected


def validate_knowledge(documents):
    if not isinstance(documents,list) or not documents:
        raise ValueError('Knowledge base must be a nonempty list')
    prepare_evidence(documents,len(documents),10**12)
    for doc in documents:
        if not isinstance(doc.get('title'),str) or not doc['title'].strip():
            raise ValueError('Knowledge document needs a title')
        for key in ('intents','questions'):
            if not isinstance(doc.get(key),list) or not doc[key] or any(not isinstance(x,str) or not x.strip() for x in doc[key]):
                raise ValueError(f'Knowledge document needs nonempty {key}')
