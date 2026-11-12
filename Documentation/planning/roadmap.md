# Roadmap

## Outcome

A dissertation, submitted by 11:00 on 28 April 2027, that answers the four
research questions in `Documentation/research/requirements.md` with evidence
that traces to saved run records.

Last updated: 2026-11-12. This follows the workplan in the signed project brief;
dates inside a month are targets, not commitments.

## Milestones

| Milestone | Outcome | Entry condition | Exit evidence | Target | Status |
| --- | --- | --- | --- | --- | --- |
| M1 Data foundation | Leaf-grouped source split; frozen manifests and class mapping for PlantDoc and Field-PV; duplicate screening across sets | Decisions DEC-001 to DEC-007 | Manifests and tests in the repository | End of November 2026 | In progress (split v2 done) |
| M2 Pipeline | Evaluation harness and v2 training runner, proven by a smoke run | M1; GPU route chosen | Smoke run record; tests | Early December 2026 | Not started |
| M3 Baselines | C0 runs for four core models and the reference model, three seeds; first measured gap | M2; protocol numbers fixed | Run records; gap table with intervals | Before 20 December 2026 | Not started |
| M4 January deliverable | Draft table of contents, technical chapter, revised workplan | M1 to M3 as far as complete; content agreed with supervisor | Submitted document | **13 January 2027, 11:00** | Not started |
| M5 Methods | C1 and C2, the component ablation, then C3 | M3; design note for the transformer adaptations | Run records for each condition | End of February 2027 | Not started |
| M6 Comparison and analysis | Vision-language comparison; statistics; calibration and uncertainty; attribution figures | M3 (and M5 for the full analysis) | Result tables and figures generated from saved outputs | Mid March 2027 | Not started |
| M7 Optional extension | At most one or two of: added field data, LoRA, ImageNet-21k contrast | M5 and M6 complete with time in hand | Run records | March 2027 | Not started |
| M8 Report | Complete draft, supervisor feedback, final revision | M6 | Submitted report and code | **28 April 2027, 11:00** | Not started |

Writing runs alongside: literature notes in November and December; methodology
with M1 to M3; results chapters as each milestone closes.

## Chapter map (provisional; confirm the template at the 4 December lecture)

| Chapter | Fed by |
| --- | --- |
| Introduction | `requirements.md` |
| Background and related work | `papers/` notes, `references.bib` |
| Problem analysis and design | `protocol.md`, `datasets.md`, `DECISIONS.md` |
| Implementation | `src/`, tests, `EVIDENCE.md` (capabilities) |
| Experiments and results | Run records, `EVIDENCE.md` (experiments) |
| Discussion and limitations | Threats to validity in `protocol.md`; error and uncertainty analyses |
| Conclusion | Research questions answered one by one |

The technical chapter for January is most naturally the data and evaluation
design: the leakage audit, split v2, the class mapping and the matched-label
rules, with the first baseline gap if M3 is complete.

## Dependencies

- Owner decisions listed in `STATE.md`.
- A hosted GPU with enough quota for 48 to 60 training runs, depending on
  DEC-011 (roughly 40 to 55 T4-hours with overhead; an estimate extrapolated
  from the March 2026 runs, not a measurement for the new models).
- About 1 GB of external storage for PlantDoc and Field-PV; more if the potato
  sets or PlantWild are used.
- Supervisor agreement on the content of the January deliverable.

## Scope control

- The core (M1 to M6) comes before any optional item.
- A new method, dataset or model is added only by a decision in `DECISIONS.md`
  that names what it replaces or what question it answers.
- If compute or time runs short, drop in this order: optional ablations, the
  reference model beyond C0, C3 on all four models (keep it on ResNet50 and
  ViT-Small), the potato field sets.

## Delivery risks

| Risk | Response |
| --- | --- |
| GPU quota or disconnections | Interruption-safe runs; one model and seed per session; Kaggle as a second route |
| External data problems (access, licence, duplicates) | PlantDoc and Field-PV are both already located; potato sets are additions, not dependencies |
| Methods take longer than planned | The ladder is ordered so that each completed rung is reportable |
| Late changes of scope | Record in `DECISIONS.md`; protect M4 and M8 dates |
