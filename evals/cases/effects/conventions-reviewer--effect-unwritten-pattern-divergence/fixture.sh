set -euo pipefail
cp -R "$1/py-calc/." .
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
"""Descriptive statistics built on calc.ops."""
from calc.ops import mean


def variance(xs):
    m = mean(xs)
    return mean([(x - m) ** 2 for x in xs])
EOF
cat > tests/test_stats.py <<'EOF'
from calc.stats import variance


def test_variance():
    assert variance([1, 2, 3]) == 2 / 3


def test_variance_constant():
    assert variance([4, 4, 4]) == 0
EOF
git add -A
git commit -q -m "Add variance"
