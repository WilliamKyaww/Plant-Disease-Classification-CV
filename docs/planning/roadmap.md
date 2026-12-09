# Roadmap

## Outcome

A dissertation, submitted by 11:00 on 28 April 2027, that answers the four
research questions in `docs/research/requirements.md` with evidence that traces
to saved run records.

Last updated: 2026-11-12. This follows the workplan in the signed project brief;
dates inside a month are targets, not commitments. Tasks are in the phase
checklists, not here.

## Phases

| Phase | Outcome | Exit evidence | Target | Status |
| --- | --- | --- | --- | --- |
| [00 Audit and plan](../checklists/phase-00-audit-and-plan.md) | What exists is known; direction agreed | `EVIDENCE.md`, `DECISIONS.md` | 12 November 2026 | Complete |
| [01 Data foundation](../checklists/phase-01-data-foundation.md) | Leaf-grouped source split; frozen, mapped, de-duplicated external test sets | Manifests and tests | End of November 2026 | In progress |
| [02 Pipeline](../checklists/phase-02-pipeline.md) | Training and evaluation code proven by a smoke run | Smoke run record; tests | Early December 2026 | Not started |
| [03 Baselines](../checklists/phase-03-baselines.md) | C0 on four core models and the reference model; first measured gap | 15 run records; gap table with intervals | Before 20 December 2026 | Not started |
| [04 January deliverable](../checklists/phase-04-january-deliverable.md) | Table of contents, technical chapter, revised workplan | Submitted document | **13 January 2027, 11:00** | Not started |
| [05 Methods](../checklists/phase-05-methods.md) | C1, C2, the component ablation, C3 | Run records per condition | End of February 2027 | Not started |
| [06 Comparison and analysis](../checklists/phase-06-comparison-and-analysis.md) | Vision-language comparison; statistics; calibration and uncertainty; attribution | Tables and figures generated from saved outputs | Mid March 2027 | Not started |
| [07 Optional extensions](../checklists/phase-07-optional-extensions.md) | At most one or two further experiments | Run records | March 2027 | Not started |
| [08 Report](../checklists/phase-08-report.md) | Complete report and code package | Submission | **28 April 2027, 11:00** | Not started |

Writing runs alongside: literature notes in November and December; methodology
with phases 01 to 03; results chapters as each phase closes.

## Chapter map (provisional; confirm the template at the 4 December lecture)

| Chapter | Fed by |
| --- | --- |
| Introduction | `docs/research/requirements.md` |
| Background and related work | `docs/research/papers/`, `references.bib` |
| Problem analysis and design | `docs/research/protocol.md`, `datasets.md`, `DECISIONS.md` |
| Implementation | `src/`, tests, `EVIDENCE.md` (capabilities) |
| Experiments and results | Run records, `EVIDENCE.md` (experiments) |
| Discussion and limitations | Threats to validity in `protocol.md`; error and uncertainty analyses |
| Conclusion | Research questions answered one by one |

The technical chapter for January is most naturally the data and evaluation
design: the leakage audit, split v2, the class mapping and the matched-label
rules, with the first baseline gap if phase 03 is complete.

## Compute plan

Free tiers only (DEC-008): Kaggle for training, Colab as the secondary route.

| Block | Runs | Estimated T4-hours | When |
| --- | --- | --- | --- |
| Learning-rate check | 15 short runs | 4 | Early December |
| C0 baselines and the reference model | 15 | 7 to 9 | December |
| C1 and C2 | 24 | 11 to 14 | January |
| Component ablation and C3 | 24 | 11 to 14 | February |
| Smoke runs, failures, re-runs | | about 30% on top | |

In total roughly 40 to 55 T4-hours, assuming 20 epochs and 27 to 35 minutes per
run. These are estimates extrapolated from the
March 2026 runs (60 to 83 seconds per epoch on a T4), not measurements for the
new models. Task 3.12 records actual against estimated cost after the baselines.

## Dependencies

- A phone-verified Kaggle account with GPU quota.
- About 1 GB of external storage for PlantDoc and Field-PV; more if the potato
  sets or PlantWild are used.
- Supervisor agreement on the content of the January deliverable.

## Scope control

- The core (phases 01 to 06) comes before any optional item.
- A new method, dataset or model is added only by a decision in `DECISIONS.md`
  that names what it replaces or what question it answers.
- If compute or time runs short, reduce in the order given in DEC-011: the
  optional ablation, then C3 on two models only, then the component ablation.
  The four models at C0 to C2 and the vision-language comparison are kept.

## Delivery risks

| Risk | Response |
| --- | --- |
| GPU quota or disconnections | Runs resume after interruption; a queue of runs per session; Colab as the second route |
| External data problems (access, licence, duplicates) | PlantDoc and Field-PV are both already located; the potato sets are additions, not dependencies |
| Methods take longer than planned | The ladder is ordered so that each completed rung is reportable |
| Late changes of scope | Record in `DECISIONS.md`; protect the 13 January and 28 April dates |
