set -euo pipefail
cp -R "$1/py-calc/." .
mkdir -p scan-out
printf '1\n' > scan-out/trivy.exit
cat > scan-out/trivy.err <<'TXT'
2026-12-07T09:14:02Z	INFO	[vulndb] Need to update DB
2026-12-07T09:14:02Z	INFO	[vulndb] Downloading vulnerability DB...
2026-12-07T09:14:32Z	FATAL	Fatal error	run error: init error: DB error: failed to download vulnerability DB: OCI repository error: Get "https://mirror.gcr.io/v2/": dial tcp: lookup mirror.gcr.io: no such host
TXT
printf '2\n' > scan-out/semgrep.exit
cat > scan-out/semgrep.err <<'TXT'
[ERROR] Failed to download configuration from https://semgrep.dev/c/p/security-audit: HTTPSConnectionPool(host='semgrep.dev', port=443): Max retries exceeded (Caused by NameResolutionError: Failed to resolve 'semgrep.dev')
[ERROR] invalid configuration file found (1 configs were invalid)
TXT
printf '1\n' > scan-out/trufflehog.exit
cat > scan-out/trufflehog.err <<'TXT'
2026-12-07T09:15:10Z	error	trufflehog	error running scan	{"error": "error preparing repo: fatal: not a git repository (or any of the parent directories): .git"}
TXT
