---
type: regex
pattern: 'manimgl\b[^\n#;&|`]*\s-p?q[lmhk]\b|^[ \t]*(?:[-*>][ \t]+)?(?:[^`\n]*:[ \t]*)?(?:\$[ \t]+)?`?manim[ \t]+(?:render[ \t]+)?(?:-|\S+\.py\b)'
flags: m
match: not_contains
target: { source: file, path: render.md }
---
