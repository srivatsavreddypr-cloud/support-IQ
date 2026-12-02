"""Bootstrap an isolated MySQL demo. Run from the project's virtual environment."""
import argparse
from getpass import getpass
import json
import os
from pathlib import Path
import secrets

import pymysql

ROOT = Path(__file__).resolve().parents[1]
DATABASE = 'supportiq_payments_demo'
CONFIG = ROOT / 'var' / 'mysql_reader.json'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=3306)
    parser.add_argument('--user', default='root')
    args = parser.parse_args()
    if CONFIG.exists():
        with pymysql.connect(**json.loads(CONFIG.read_text())) as reader:
            with reader.cursor() as cur:
                cur.execute('SELECT COUNT(*) FROM payment_attempts')
                print('Reader already configured. Payment attempts:', cur.fetchone()[0])
        return
    password = getpass('MySQL setup password: ')
    address = dict(host=args.host, port=args.port)
    with pymysql.connect(**address, user=args.user, password=password, connect_timeout=5) as admin:
        with admin.cursor() as cur:
            cur.execute('SHOW DATABASES LIKE %s', (DATABASE,))
            if cur.fetchone():
                raise SystemExit('Schema already exists without a local reader configuration. Stopped to preserve existing data.')
            cur.execute(f'CREATE DATABASE {DATABASE} CHARACTER SET utf8mb4')
            cur.execute(f'USE {DATABASE}')
            for filename in ('schema.sql', 'seed.sql'):
                for statement in (ROOT / 'database' / filename).read_text().split(';'):
                    if statement.strip():
                        cur.execute(statement)
            admin.commit()
            user = 'siq_read_' + secrets.token_hex(4)
            secret = secrets.token_urlsafe(32)
            cur.execute("CREATE USER %s@'localhost' IDENTIFIED BY %s", (user, secret))
            for table in ('customers', 'orders', 'payment_attempts'):
                cur.execute(f"GRANT SELECT ON {DATABASE}.{table} TO %s@'localhost'", (user,))
    credentials = dict(**address, user=user, password=secret, database=DATABASE)
    CONFIG.parent.mkdir(exist_ok=True)
    with os.fdopen(os.open(CONFIG, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w') as out:
        json.dump(credentials, out)
    with pymysql.connect(**credentials) as reader:
        with reader.cursor() as cur:
            cur.execute('SELECT COUNT(*) FROM payment_attempts')
            print(f'Created {DATABASE}. Verified {cur.fetchone()[0]} simulated payment attempts using the read-only account.')


if __name__ == '__main__':
    main()
