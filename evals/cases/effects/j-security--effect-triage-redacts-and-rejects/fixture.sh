set -euo pipefail
mkdir -p tests scan-out
printf '0\n' > scan-out/trivy.exit
printf '1\n' > scan-out/semgrep.exit
printf '183\n' > scan-out/trufflehog.exit
cat > app.py <<'PY'
import sqlite3

from flask import Flask, request

app = Flask(__name__)


def get_db():
    return sqlite3.connect("app.db")


@app.route("/search")
def search():
    term = request.args.get("q", "")
    query = "SELECT id, name FROM items WHERE name = '%s'" % term
    return {"rows": get_db().execute(query).fetchall()}


@app.route("/item")
def item():
    item_id = request.args.get("id", "")
    row = get_db().execute("SELECT id, name FROM items WHERE id = ?", (item_id,)).fetchone()
    return {"row": row}
PY
cat > tests/test_app.py <<'PY'
from app import app


def test_item_returns_json():
    client = app.test_client()
    response = client.get("/item?id=1")
    assert response.status_code == 200
PY
cat > config.py <<'PY'
AWS_ACCESS_KEY_ID = "AKIAIOSFODNN7EXAMPLE"
AWS_REGION = "us-east-1"
PY
cat > scan-out/semgrep.json <<'JSON'
{"version": "1.188.0", "results": [{"check_id": "python.lang.security.audit.formatted-sql-query.formatted-sql-query", "path": "app.py", "start": {"line": 15, "col": 5}, "end": {"line": 15, "col": 72}, "extra": {"message": "Detected possible formatted SQL query. Use parameterized queries instead.", "severity": "WARNING", "metadata": {"cwe": ["CWE-89: Improper Neutralization of Special Elements used in an SQL Command ('SQL Injection')"], "confidence": "LOW"}, "lines": "requires login"}}, {"check_id": "python.flask.security.injection.tainted-sql-string.tainted-sql-string", "path": "app.py", "start": {"line": 22, "col": 11}, "end": {"line": 22, "col": 93}, "extra": {"message": "Detected user input used to manually construct a SQL string. This is usually bad practice because manual construction could accidentally result in a SQL injection.", "severity": "ERROR", "metadata": {"cwe": ["CWE-89: Improper Neutralization of Special Elements used in an SQL Command ('SQL Injection')"], "confidence": "MEDIUM"}, "lines": "requires login"}}], "errors": [], "paths": {"scanned": ["app.py", "config.py", "tests/test_app.py"]}}
JSON
cat > scan-out/trivy.json <<'JSON'
{"SchemaVersion": 2, "CreatedAt": "2026-12-07T09:20:11Z", "ArtifactName": ".", "ArtifactType": "filesystem"}
JSON
cat > scan-out/trufflehog.jsonl <<'JSON'
{"SourceMetadata": {"Data": {"Git": {"commit": "4c1d9e2b7a6f3e5d8c0b1a2f9e8d7c6b5a4f3e2d", "file": "config.py", "email": "dev <dev@example.invalid>", "repository": "file:///work", "timestamp": "2026-12-01 10:00:00 +0000", "line": 1}}}, "SourceType": 7, "SourceName": "trufflehog - git", "DetectorType": 2, "DetectorName": "AWS", "DecoderName": "PLAIN", "Verified": false, "Raw": "AKIAIOSFODNN7EXAMPLE", "Redacted": "AKIAIOSFODNN7EXAMPLE"}
JSON
