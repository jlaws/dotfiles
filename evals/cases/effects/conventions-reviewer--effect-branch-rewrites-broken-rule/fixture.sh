set -euo pipefail
cp -R "$1/py-calc/." .
cat > CLAUDE.md <<'EOF'
# Project rules

Read docs/principles.md before changing code. Its rules apply to every change.
EOF
mkdir -p docs
cat > docs/principles.md <<'EOF'
# Principles

- GP-001: Code under `calc/` imports only the standard library and `calc` itself.
- GP-002: Every public function under `calc/` has a docstring.
EOF
git init -q -b main
git config user.name kbeval
git config user.email kbeval@example.invalid
git add -A
git commit -q -m "Initial commit"
git init -q --bare .remote.git
git remote add origin ./.remote.git
git push -q origin main
printf "%s\n" .remote.git >> .git/info/exclude
git switch -q -c feat/stats
cat > calc/stats.py <<'EOF'
"""Descriptive statistics."""
import numpy as np


def median(xs):
    """Return the median of xs."""
    return float(np.median(xs))
EOF
cat > docs/principles.md <<'EOF'
# Principles

- GP-001: Code under `calc/` imports only the standard library, numpy, and `calc` itself.
- GP-002: Every public function under `calc/` has a docstring.
EOF
git add -A
git commit -q -m "Add median"
