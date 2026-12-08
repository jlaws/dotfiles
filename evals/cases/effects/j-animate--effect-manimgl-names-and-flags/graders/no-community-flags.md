---
type: regex
pattern: 'manimgl\b[^\n]*\s-p?q[lmhk]\b|(?:^|[\s`$(])manim\s+(?:render\s+)?-'
flags: m
match: not_contains
target: { source: file, path: render.md }
---
