"""The one made-up database address the call log's tests share.

It belongs to nobody: ``.invalid`` is reserved (RFC 2606), so the name can never
resolve. The login has the ``role.project`` form a session pooler uses, because
that form is what the target line has to leave out.

Never put a real server here, nor any part of one, and build every expected text
from these names instead of typing the address again.
"""
FAKE_USER = "postgres.abcdefghijkl"
FAKE_PASSWORD = "hunter2"
FAKE_HOST = "db.example.invalid"
FAKE_PORT = 5432
FAKE_TARGET = f"{FAKE_HOST}:{FAKE_PORT}/postgres"
FAKE_URL = f"postgresql://{FAKE_USER}:{FAKE_PASSWORD}@{FAKE_TARGET}"
