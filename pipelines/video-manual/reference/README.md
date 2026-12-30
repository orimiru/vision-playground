# Reference procedures — for evaluation only

`<sample>.json` is a procedure written by a reviewer (the coding agent that built this
pipeline) on 2026-12-31 by looking at contact sheets of the published clip, one frame per
second and denser where needed. It is **not model output** and is **never given to the
model**; nothing on the site shows its text.

`<sample>.review.json` is the reviewer's verdict for each generated step — `right`,
`partly` or `wrong` — against that reference. It names the `textHash` of the manual it
judges; the pipeline attaches verdicts only when the hash matches the text it has just
generated, so a review can never be published next to different text. The counts appear on
the page as "Our check".

Rules used for a verdict (title + instruction decide; tools and check are noted):

- `right` — a worker following the step would do what the video shows in that time range;
  generic names ("green circuit board" for a memory module) are accepted.
- `partly` — the main action is right but something material is wrong, missing or added
  (a wrong object, an invented sub-action, two reference steps merged with one of them lost).
- `wrong` — the step describes something that does not happen in that time range.
