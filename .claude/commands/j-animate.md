---
name: j-animate
description: "Write and render a math or concept animation with Manim (ManimGL or Manim Community): a scene file, a low-quality draft checked from extracted frames, then the final video. Use when you want an animated explanation of a formula, algorithm, or concept as a video file. Do NOT use for web UI animation (use /j-frontend) or a static or interactive HTML explainer (use /j-explain)."
argument-hint: "<concept to animate, or a scene file to render; default: ask>"
---

Read `~/.claude/references/frontend/manim-animation-patterns.md` before writing any scene code.

## Phase 1: Scope and storyboard

Resolve the topic from arguments: $ARGUMENTS. If none, ask what to animate, for whom, and how long.
Write a storyboard of three to seven beats. Each beat is one idea: what is on screen, what changes, and
the sentence it should leave the viewer with.

## Phase 2: Pick the library

Find which library is present: `manimgl -v`, `manim --version`, or the import an existing scene file
uses. Never mix the two APIs in one file. If neither is installed, say so, name the install command for
the one you recommend, and ask before installing anything.

## Phase 3: Write the scene

One scene file, one `Scene` class per storyboard, named for the topic. Use the reference's mapping
table for every name and flag; the remembered form is often the other library's.

## Phase 4: Render a draft and check it

Render at low quality to a file, and never open a window: pass the scene name and the write flag. Then
check the draft without watching it, as the reference describes: read the final frame, read a frame
pulled at each beat, and compare the duration with the storyboard. Fix overlap, text that runs off
frame, unreadable sizes, and wrong math before the final render.

## Phase 5: Final render and report

Render at high quality. Report the scene file, the video path, its duration and resolution, the library
and version, and what the frames showed. If a render was not possible (no library, no ffmpeg, no LaTeX
for a formula), say the render is unverified and give the exact command to run.

### Cross-References

- **/j-explain**: a self-contained HTML explainer instead of a video.
- **/j-frontend**: animation inside a web UI.
