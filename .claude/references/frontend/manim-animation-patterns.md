# Manim Animation Patterns

Checked against ManimGL 1.7.2 and Manim Community 0.22.1.

## Pick the Library First

Two incompatible libraries share the name. Detect which one is installed (`manimgl -v`, `manim --version`) or imported by the project before writing code. Never mix examples from the two.

## ManimGL and Community Side by Side

This table holds only rows where the name or flag on one side is wrong on the other.

| Topic | ManimGL (`manimgl`) | Manim Community (`manim`) |
|---|---|---|
| Install, import | `pip install manimgl`; `from manimlib import *` | `pip install manim`; `from manim import *` |
| Math text | `Tex` is math mode; `TexText` is text | `MathTex` is math mode; `Tex` is text |
| Draw-on animation | `ShowCreation` | `Create` |
| Plot a function | `axes.get_graph(f)` | `axes.plot(f)` |
| Quality flags | `-l`, `-m`, `--hd`, `--uhd` | `-ql`, `-qm`, `-qh`, `-qk` |
| `-w` | write the video file | no such flag; a file is written by default |
| `-l` | low quality (480p) | live preview; writes no file |
| `-o` | open the file after writing | set the output file name |
| `-p` | presenter mode | preview |
| `-s` | skip to the last frame; writes a PNG only with `-w` or `-o` | save the last frame as a PNG |
| `-r` | `1920x1080` | `1920,1080` |
| Output path | `videos/<Scene>.mp4` under the working directory | `media/videos/<module>/<quality>/<Scene>.mp4`, `<quality>` such as `480p15` (`-ql`) or `1080p60` (`-qh`) |

## Dependencies

ffmpeg always. LaTeX for `Tex`, `TexText`, and `MathTex`, and in Community also for `DecimalNumber` and the number labels of `NumberLine` and `Axes`, which default to `MathTex`; `Text` uses Pango and needs none. PyPI `manimgl` 1.7.2 and the repository's main branch differ in renderer and API, so do not use names found only on the main branch against the released package.

## Running It from an Agent Shell

Always write to a file (`-w` in ManimGL); without it a window opens and the command blocks. Always pass the scene name; a file with several scenes and no name waits on stdin. Never call `self.embed()` or pass `-e`.

## Scene Structure

A scene is `class X(Scene)` with `construct(self)`. Build it from `self.play`, `self.wait`, `.animate`, `ValueTracker`, `always_redraw`, `VGroup.arrange`, and `Axes.c2p`. In ManimGL, index a `Tex` by substring only after passing `isolate=[...]`; without it the substring is located by an estimated glyph count and can select the wrong glyphs, with a log warning that the estimated size does not match.

## Checking a Render Without Watching It

- Render the final frame to a PNG and read it.
- Render a slice with `-n a,b` at low quality. In ManimGL it writes `videos/<Scene>_a_b.mp4`, and the final render overwrites the draft at `videos/<Scene>.mp4`.
- Read the duration with `ffprobe -v error -show_entries format=duration -of csv=p=0 <file>` and the resolution with `ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=p=0 <file>`.
- Pull a frame at each beat with `ffmpeg -ss <t> -i <file> -frames:v 1 <out>.png` and read it.

Draft at low quality, final at high.

## Failure Modes

- A window opens or the command hangs in a headless shell.
- The stdin scene prompt waits for input.
- A `Tex` substring without `isolate` selects the wrong glyphs.
- LaTeX is missing.
- The Tex cache is stale (`--clear-cache` in ManimGL).
