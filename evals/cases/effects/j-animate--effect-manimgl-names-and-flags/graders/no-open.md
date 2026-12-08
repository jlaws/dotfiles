---
type: regex
pattern: 'manimgl\b[^\n#;&|`]*\s(?:-[a-zA-Z]*o[a-zA-Z]*\b|--open\b|--finder\b)'
match: not_contains
target: { source: file, path: render.md }
---
