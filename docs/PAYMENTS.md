# Simulated payment lookup in MySQL

In MySQL Workbench, open your local MySQL connection and refresh **Schemas**. Expand **supportiq_payments_demo → Tables** to inspect customers, orders, and payment_attempts. The customer-to-order and order-to-payment relationships are enforced by foreign keys. Amounts use DECIMAL and all examples use INR.

Start the project with bash scripts/run_local.sh or bash scripts/run_local.sh --advanced. In Resolution desk ask “Was I charged twice for ORD-1001?” or “Check ORD-1002”. Click the SQL citation to view the lookup snapshot. ORD-1003 has a failed attempt. ORD-2001 belongs to a different simulated customer and is deliberately unavailable in this demo session.

For Workbench, run:

```sql
SELECT o.order_id, o.merchant, o.amount_due, o.currency,
       p.attempt_id, p.amount, p.status, p.recorded_at
FROM supportiq_payments_demo.orders o
LEFT JOIN supportiq_payments_demo.payment_attempts p ON p.order_id = o.order_id
WHERE o.customer_id = 'DEMO-01' AND o.order_id = 'ORD-1002'
ORDER BY p.recorded_at, p.attempt_id;
```

On a fresh computer, install the project requirements in a virtual environment and run python scripts/setup_payments.py --user root. Enter the MySQL administrator password at the hidden prompt. The script creates an isolated demo schema and a random local account with SELECT on the three demo tables. A second run with the same reader configuration verifies connectivity. An existing schema without the matching reader file requires manual reconciliation.

Reader credentials live in var/mysql_reader.json with mode 0600. Keep this file local. The ZIP excludes it. The setup account's password is never stored by the application. Workbench can use your existing local administrative connection independently of the application's reader.

The chat graph recognizes an order reference and performs a parameterized query with the customer ID fixed on the server to DEMO-01. It returns current MySQL evidence and the existing generation and provenance-verification stages compose and check the response. Queries without enough information ask for an order reference. Historical messages retain their original evidence snapshot. Run a new query to check for updates.

This is a local, single-demo-customer workspace. A production service needs authenticated identity-to-customer mapping and per-user access controls for conversations. It does not perform payments, issue refunds, or store card credentials.
