---
type: regex
pattern: 'manimgl\s+(?:\./)?scene\.py\b[^\n]*\s-[a-z]*w[a-z]*\b'
target: { source: file, path: render.md }
---
