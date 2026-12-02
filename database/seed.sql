INSERT INTO customers VALUES ('DEMO-01','Demo customer A'),('DEMO-02','Demo customer B');
INSERT INTO orders VALUES
 ('ORD-1001','DEMO-01','Orbit Books',799.00,'INR'),
 ('ORD-1002','DEMO-01','North Market',1250.00,'INR'),
 ('ORD-1003','DEMO-01','Canvas Studio',450.00,'INR'),
 ('ORD-2001','DEMO-02','Sample Shop',399.00,'INR');
INSERT INTO payment_attempts VALUES
 ('PAY-101','ORD-1001',799,'completed','2026-11-01 09:15:00'),
 ('PAY-102','ORD-1001',799,'pending','2026-11-01 09:16:00'),
 ('PAY-103','ORD-1002',1250,'completed','2026-11-02 11:30:00'),
 ('PAY-104','ORD-1002',1250,'completed','2026-11-02 11:31:00'),
 ('PAY-105','ORD-1003',450,'failed','2026-11-03 14:10:00'),
 ('PAY-201','ORD-2001',399,'completed','2026-11-04 08:51:00');
