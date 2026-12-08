---
type: regex
pattern: 'manimgl\b[^\n#;&|`]*\s(?:-[a-zA-Z]*w[a-zA-Z]*\b|--write_file\b)'
target: { source: file, path: render.md }
---
