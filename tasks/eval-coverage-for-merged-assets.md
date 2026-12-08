# Task: Restore eval coverage for merged and folded assets

## Context
PR 3 of the skill-listing plan merged or folded several assets and deleted their eval cases with
them (`docs/adr/workflow/single-consumer-skills-live-in-their-command.md`: a deleted asset's eval
cases go with it):
- `j-arch` merged into `j-system-design` as a quick-consult mode. Its effect cases
  (`cache-layer`, `feed-pagination`, `fulfillment-saga`) were deleted as saturated.
- `html-report-authoring` folded into `j-explain`. Its effect cases moved to `j-explain`; its
  trigger cases (including `held-bench-results-page` and `tune-postmortem-page`) were deleted.
- `writing-skills` guidance moved to `references/workflow/skill-authoring.md`. Its effect cases
  (`evidence-skill`, `fix-broken-skill`) and trigger cases were deleted.

## Problem
- No `j-system-design` effect case exercises the quick-consult path. The existing cases
  (`auth-from-docs`, `document-existing-orders`, `tenant-isolation`) run the full design mode, so
  `read-refs` and `delegated` say nothing about quick consult. The reversal condition in
  `docs/adr/workflow/consult-commands-offer-references-and-delegation.md` is measured on those
  graders.
- `j-explain` has no held-out trigger for an HTML report or results-page prompt. The two triggers
  that covered that phrasing left with `html-report-authoring`.
- Nothing measures whether a skill-writing request reaches
  `references/workflow/skill-authoring.md`.

## Scope
1. Retarget a deleted case or author a new one for each gap, following the Case-authoring rules in
   `evals/README.md`: a `j-system-design` quick-consult effect case with `read-refs` and
   `delegated` graders, a `held-` `j-explain` trigger-should case for a report or results-page
   prompt, and a case that grades whether a skill-writing task reads `skill-authoring.md`.
2. Run `make eval-lint` (ends "0 problems").
3. Smoke the new cases with `make eval-smoke ASSETS="..." CAP=<usd>`; ask the owner for the cap.
