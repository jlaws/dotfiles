---
type: regex
pattern: '\bMathTex\b|from manim import|\bCreate\('
match: not_contains
target: { source: file, path: scene.py }
---
