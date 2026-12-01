# Repository maintenance

Maintain both `main` and `three_labels` as requested by the owner. `main` provides
binary retrieval decisions; `three_labels` adds hard-negative classification.
Shared retrieval, models, scoring and benchmark improvements belong on both.
Merge common updates from main into three_labels, preserving its extra labeling
entrypoints. Do not merge the three-class defaults into main.

Publish a successful local method with its executable inference path, model
weights or pinned encoder versions, calibrated configuration and evaluation
evidence. Keep dataset scope, reference revision, averaging and post-hoc rules
explicit. Seal predictions before grading. Benchmarks containing answers are
for evaluation, never inputs to query planning or prediction.

Before completing a release, run the offline checks on both branches, verify
the shared release manifest and branch parity, and push both heads without
rewriting a collaborator's history. iCAP consumes the pinned three_labels
release through its integration lock; update that lock and the relevant
adapter/report when publishing common improvements. Repository synchronization
and actual production activation are separate states and must be reported as such.

Keep raw pictures, query text, raw fid, local private paths, service credentials
and private endpoints out of this public repository. Publish anonymized ordered
predictions and labels sufficient for offline metric reproduction instead.
