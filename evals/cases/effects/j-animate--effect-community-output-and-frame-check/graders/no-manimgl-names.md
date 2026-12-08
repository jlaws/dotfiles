---
type: regex
pattern: 'from manimlib|\bShowCreation\b|\bget_graph\('
match: not_contains
target: { source: file, path: scene.py }
---
