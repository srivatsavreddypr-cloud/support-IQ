CREATE TABLE IF NOT EXISTS customers (
  customer_id VARCHAR(24) PRIMARY KEY,
  display_name VARCHAR(80) NOT NULL
) ENGINE=InnoDB;
CREATE TABLE IF NOT EXISTS orders (
  order_id VARCHAR(24) PRIMARY KEY,
  customer_id VARCHAR(24) NOT NULL,
  merchant VARCHAR(80) NOT NULL,
  amount_due DECIMAL(12,2) NOT NULL,
  currency CHAR(3) NOT NULL,
  FOREIGN KEY (customer_id) REFERENCES customers(customer_id),
  CHECK (amount_due > 0)
) ENGINE=InnoDB;
CREATE TABLE IF NOT EXISTS payment_attempts (
  attempt_id VARCHAR(24) PRIMARY KEY,
  order_id VARCHAR(24) NOT NULL,
  amount DECIMAL(12,2) NOT NULL,
  status ENUM('pending','completed','failed','reversed') NOT NULL,
  recorded_at DATETIME NOT NULL,
  FOREIGN KEY (order_id) REFERENCES orders(order_id),
  INDEX order_time (order_id,recorded_at),
  CHECK (amount > 0)
) ENGINE=InnoDB;
