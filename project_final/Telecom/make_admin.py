"""Make an existing user an admin.

Usage (run inside the Telecom folder, with the app stopped):
    python make_admin.py Suresh
"""
import os
import sqlite3
import sys

if len(sys.argv) != 2:
    sys.exit("Usage: python make_admin.py <username>")

name = sys.argv[1]
db = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.db")
if not os.path.exists(db):
    sys.exit("app.db not found next to this script. Put make_admin.py in the Telecom folder.")

con = sqlite3.connect(db)
cur = con.execute("UPDATE users SET role='admin' WHERE username=?", (name,))
con.commit()

if cur.rowcount == 0:
    print(f"No user named '{name}'. Existing users:")
else:
    print(f"Done: {cur.rowcount} account(s) named '{name}' are now admin.")

for row in con.execute("SELECT id, username, role FROM users"):
    print("  ", row)
con.close()
