from decimal import Decimal
from supportiq.payments import PaymentLookup


def test_only_completed_attempts_count(tmp_path, monkeypatch):
    config = tmp_path / 'configured'
    config.touch()
    lookup = PaymentLookup(config)
    order = dict(merchant='Demo merchant', currency='INR', amount_due=Decimal('50'))
    monkeypatch.setattr(lookup, 'fetch', lambda ref: [
        dict(order, attempt_id='A', status='completed', amount=Decimal('50')),
        dict(order, attempt_id='B', status='pending', amount=Decimal('50')),
    ])
    result = lookup.resolve('Charged twice for ord-1001?')
    evidence = result['evidence'][0]
    assert evidence['id'] == 'SQL-ORD-1001'
    assert 'Completed payments total INR 50.00' in evidence['content']
    assert 'exceed' not in evidence['content']


def test_requires_one_reference_before_query(tmp_path):
    lookup = PaymentLookup(tmp_path / 'absent')
    for query in ['charged twice', 'Compare ORD-1001 and ORD-2001']:
        assert lookup.resolve(query)['status'] == 'needs_clarification'
    assert lookup.resolve('ORD-1002')['status'] == 'needs_review'
