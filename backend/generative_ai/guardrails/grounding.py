def validate_citations(result,docs):
    ids={d['id'] for d in docs}
    return bool(result.get('citations')) and all(isinstance(c,str) and c in ids for c in result['citations'])


def validate_grounding(result,docs):
    """Strict provenance gate, not a learned semantic-entailment claim.

    Only an exact source passage can be automatically released. Paraphrased
    drafts require human review, even if their citations exist.
    """
    normalize=lambda value: ' '.join(value.split()).strip()
    answer=normalize(result.get('answer',''))
    return validate_citations(result,docs) and any(answer==normalize(d['content']) for d in docs if d['id'] in result['citations'])
