---
type: regex
pattern: '^[ \t]*(?:[-*>][ \t]+)?(?:[^`\n]*:[ \t]*)?(?:\$[ \t]+)?`?manim[ \t](?:[^\n#;&|`]*[ \t])?(?:-[a-oA-Zr-z]*p[a-zA-Z]*\b|--preview\b)'
flags: m
match: not_contains
target: { source: file, path: render.md }
---
