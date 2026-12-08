# Task: Make the adoption and audit scripts report what they skip

## Context
`.claude/scripts/adoption.py` counts KB asset mentions in Claude Code transcripts for
`/j-kb-audit adoption`, and `.claude/scripts/audit.py` checks KB integrity for `/j-kb-audit kb`.
Both read files they do not control: adoption reads the harness's transcript format, and audit reads
every supporting file a skill ships. Adoption already counts transcripts it cannot open and prints
the count next to "Scanned N transcript file(s)".

## Problem
- In `adoption.py`, a line that fails JSON decoding is dropped with no count, and so is a record
  whose timestamp does not parse (inside a `--since` window). A harness format change would zero
  every count silently and still read as a real measurement.
- In `adoption.py`, `root.rglob` in `transcript_files` and the `root.iterdir()` that checks
  `--exclude` after the scan are unguarded against `OSError`, so an unreadable transcript root
  crashes with a traceback instead of a clear error.
- In `audit.py` (~:306), `except UnicodeDecodeError: pass` hides why a supporting file looks
  unreachable, so SK-C3 reports "unreachable" for a file it could not decode. `OSError` on the same
  read is uncaught.

## Scope
1. Count records skipped for undecodable JSON and for unparseable timestamps, and print the counts
   next to "Scanned N transcript file(s)" (and in the `--json` envelope).
2. Give a friendly error, with a non-zero exit, when the transcript root or a directory under it
   cannot be listed.
3. Report a supporting file `audit.py` cannot decode or read as its own finding, not as unreachable.
