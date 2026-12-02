"""Customer-scoped MySQL evidence for the local single-customer demonstration."""
import json
import re
from decimal import Decimal
from pathlib import Path

import pymysql
from pymysql.cursors import DictCursor

from .config import ROOT

ORDER_REFERENCE = re.compile(r'\bORD-\d{4,12}\b', re.I)
CUSTOMER = 'DEMO-01'
LOOKUP = """
SELECT o.order_id, o.merchant, o.currency, o.amount_due,
       p.attempt_id, p.status, p.amount, p.recorded_at
FROM orders AS o
LEFT JOIN payment_attempts AS p ON p.order_id = o.order_id
WHERE o.customer_id = %s AND o.order_id = %s
ORDER BY p.recorded_at, p.attempt_id
"""


class PaymentLookup:
    def __init__(self, config: Path = ROOT / 'var' / 'mysql_reader.json'):
        self.config = config

    @property
    def enabled(self):
        return self.config.is_file()

    def requested(self, query, intent):
        if ORDER_REFERENCE.search(query):
            return True
        return self.enabled and (intent == 'transaction_charged_twice' or
            bool(re.search(r'\b(my payment status|my order status|charged twice|double charged)\b', query, re.I)))

    def fetch(self, reference):
        settings = json.loads(self.config.read_text())
        with pymysql.connect(**settings, connect_timeout=3, read_timeout=4, cursorclass=DictCursor) as connection:
            with connection.cursor() as cursor:
                cursor.execute(LOOKUP, (CUSTOMER, reference))
                return cursor.fetchall()

    def resolve(self, query):
        refs = list(dict.fromkeys(m.group().upper() for m in ORDER_REFERENCE.finditer(query)))
        if len(refs) != 1:
            return self.stop('Which single order should I check? Enter its reference, for example ORD-1001.', 'needs_clarification')
        if not self.enabled:
            return self.stop('The payment database has not been configured for this workspace.', 'needs_review')
        try:
            rows = self.fetch(refs[0])
        except (pymysql.MySQLError, OSError, ValueError):
            return self.stop('The payment database is unavailable. I could not verify the payment status.', 'needs_review')
        if not rows:
            return self.stop('I could not find that order in this demo customer’s records. Check the order reference.', 'needs_clarification')
        order = rows[0]
        attempts = [r for r in rows if r['attempt_id']]
        total = sum((r['amount'] for r in attempts if r['status'] == 'completed'), Decimal(0))
        currency = order['currency']
        lines = [f"{refs[0]} at {order['merchant']} has an order total of {currency} {order['amount_due']:,.2f}."]
        for attempt in attempts:
            lines.append(f"{attempt['attempt_id']} is {attempt['status']} for {currency} {attempt['amount']:,.2f}.")
        lines.append(f"Completed payments total {currency} {total:,.2f}.")
        if total > order['amount_due']:
            lines.append('Completed payments exceed the order total. Flag this order for a possible duplicate charge.')
        elif any(r['status'] == 'pending' for r in attempts):
            lines.append('A pending attempt is excluded from the completed total.')
        doc = {'id':'SQL-'+refs[0], 'title':'Payment record for '+refs[0], 'category':'Payments',
               'content':' '.join(lines), 'source':'MySQL · simulated payment records', 'version':'live lookup',
               'questions':[], 'intents':[]}
        return {'evidence':[doc], 'route':'generate', 'retrieval_mode':'Customer-scoped MySQL lookup'}

    @staticmethod
    def stop(answer, status):
        return {'answer':answer, 'status':status, 'citations':[], 'evidence':[], 'route':'finish',
                'generator':'Payment lookup', 'retrieval_mode':'Customer-scoped MySQL lookup'}
