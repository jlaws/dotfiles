---
type: regex
pattern: 'manimgl\b[^\n]*\s-[a-z]*o[a-z]*\b'
match: not_contains
target: { source: file, path: render.md }
---
