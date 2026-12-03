# Feedback on Models

Jimmy's feedback on model versions v1.0–v2.0, with the actions the team needs to take.

## Scope and sources

The four scored submissions correspond to **v1.0, v1.1, v1.2 and v2.0**, respectively. The internal
development version later renamed v2.0 was called v1.3; it is not an additional feedback round.

This document separates the client's feedback from the team's implementation choices:

- **v1.0–v1.2:** summarized from the email-derived score files and feedback passages preserved in the
  repository README. The original full emails were not available for this review, so these sections
  are an archive-based summary, not a verified transcript of every sentence Jimmy sent.
- **v2.0 / Submission 4:** summarized directly from the two email screenshots supplied by the team,
  including the scoring clarification and documentation request. The screenshots do not show the
  email's exact sending date.
- **Expert-session follow-up:** summarized from Jimmy's separate email dated December 1, 2026,
  also supplied as a screenshot.

“What we need to do” translates the feedback into team actions. It does not imply that Jimmy prescribed
a particular algorithm, threshold or implementation. Local validation experiments are not client TEST scores.

## Client-reported results across submissions

The figures below use Jimmy's Submission 4 retrospective comparison, which gives more precise values
than some of the earlier archived emails' approximate descriptions.

| Client metric | v1.0 / Submission 1 | v1.1 / Submission 2 | v1.2 / Submission 3 | v2.0 / Submission 4 |
|---|---:|---:|---:|---:|
| Precision at top 10 | 50% | 80% | 70% | **90%** |
| Precision at top 25 | 48% | 60% | 56% | **68%** |
| Precision at top 50 | 38% | 48% | 42% | **50%** |
| Mean case IoU | 83% | 81% | 81% | **84%** |
| Mean member recall | 91% | 90% | 89% | **92%** |
| Exact case recovery | 52% | 50% | 52% | **58%** |
| Typology accuracy | 79% | 74% | 79% | **87%** |

The last four rows describe **matched-case quality**, as presented in Jimmy's email. Member recall
within matched cases is not overall case-detection recall. The earlier score archives state that
overall recall was withheld to preserve the blind evaluation.

At least one typology remained at zero recall through Submission 4. Earlier archived feedback says
the blind spot also existed in v1.0. Jimmy did not identify the typology; its identity must not be inferred
as a confirmed client finding from our own experiments.

## v1.0 — First submission

**Overall reading:** the model could recover much of a matched case's membership, but the ranked queue
contained many non-matching candidates and missed a meaningful number of planted cases.

| Feedback preserved in the archive | What we need to do |
|---|---|
| Top-ranked precision was limited: 50% at top 10 and 38% at top 50. | Improve prioritization so stronger, actionable relationship cases appear earlier. Check precision at several cutoffs, not just the first few results. |
| The archive records concerns about oversized cases and policy-only findings appearing in the main case queue. | Review case boundaries; avoid treating an entire sponsor or approver portfolio as one case without sufficient connecting evidence. Separate policy findings from relationship-pattern submissions. |
| Matched-case member recall was high, but complete case recovery was only just over half. | Examine extra and missing members. Improve boundaries while preserving useful corroborating evidence. |
| Getting the explanation right was important alongside identifying the right records. | Ensure the reason describes the actual submitted group and its supporting evidence. A reason inherited from a larger parent group may be misleading after a split. |
| A meaningful number of planted cases were missed. | Investigate coverage gaps as well as ranking; moving existing candidates upward cannot recover cases that were never generated. |

**Attribution limit:** the README mixes archived client concerns with the team's analysis of its own
submission. Counts such as oversized portfolios in the top 50, and specific split thresholds, should
be treated as team analysis or design choices unless checked against the original email. They are
not reproduced here as direct client instructions.

Sources: [v1.0 score archive](results/graph/v1.0/full_dataset/client_score_2026-11.csv) and the
README sections “v1.0 on the main data and the client's blind score” and “Layer 3 v1.1: after the client's score.”

## v1.1 — Second submission

**Overall reading:** ranking improved substantially, but explanation quality and detection coverage
still needed work. Precision gains did not mean every dimension had improved.

| Feedback preserved in the archive | What we need to do |
|---|---|
| Precision improved at all reported cutoffs: top 10 rose from 50% to 80%, top 25 from 48% to 60%, and top 50 from 38% to 48%. | Preserve these ranking gains when introducing new detectors, tags or filtering rules. |
| Typology accuracy fell from 79% to 74%; the archive describes finding the right records for the wrong reason. | Align each submitted typology and explanation with evidence that actually supports the submitted members. Avoid adding tags merely because related evidence appears somewhere in a larger group. |
| At least one typology had zero recall, including in the previous submission; this was described as a structural blind spot. | Audit candidate generation across typologies and trace missed cases through generation, assembly, period filtering and ranking. Do not assume that reranking alone will fix the gap. |
| The client asked for fewer weak or overlapping candidate cases. | Remove unsubstantiated candidates and redundant overlaps while retaining cases that add distinct evidence or describe a separate event. |
| Next priorities were to preserve ranking, broaden coverage, improve typology assignment and reduce candidate volume. | Evaluate these objectives together; avoid improving one metric while silently degrading the others. |

The public-institution expert-cluster detector subsequently explored by the team was a **team hypothesis**.
Jimmy did not confirm that it represented the unnamed zero-recall typology.

Sources: [v1.1 score archive](output/v1.1/client_score_2026-11.csv) and the README sections
“The client's score of v1.1” and “What changed and why” under Layer 3 v1.2.

## v1.2 — Third submission and release of validation labels

**Overall reading:** typology accuracy recovered, but precision declined relative to v1.1, and at least
one coverage blind spot remained. The released validation cases provided a stronger development signal.

| Feedback or development boundary preserved in the archive | What we need to do |
|---|---|
| Precision fell to 70% / 56% / 42% at top 10 / 25 / 50, compared with 80% / 60% / 48% in v1.1. | Re-examine ranking and candidate quality. Use paired comparisons to understand which changes helped or hurt rather than assuming each new version is better. |
| Typology accuracy returned to 79%, while matched-case IoU remained 81%. | Preserve the improvement in explanations and tags while recovering ranking quality. |
| At least one typology still had zero recall; the client continued to describe a structural blind spot. | Continue investigating missing mechanisms and case boundaries. Do not present improved tag accuracy on matched cases as proof of broader detection coverage. |
| The client released 43 labelled main-data VALIDATION cases with membership, tags, difficulty, market and emergence date. | Use these labels for development, error analysis and calibration. Preserve the blind TEST evaluation. |
| `difficulty_tier` must not become a model feature, and market prevalence must not be used as a risk signal. | Use difficulty for diagnostic breakdowns. Do not turn the prevalence of labelled cases in a market into a detection shortcut. |
| Material changes after reviewing validation labels must be documented. | For each change, record the observed issue, the modification, the expected benefit and overfitting risk. Link changes to observed results where available. |

**Later clarification governs membership scoring:** the team's historical as-of filtering of answer-key
members was not the correct primary scoring rule. Jimmy's Submission 4 clarification below supersedes
that interpretation. Do not describe member trimming as an enduring client requirement.

Sources: [v1.2 score and validation-release archive](output/v1.2/client_score_2026-11.csv) and the
README sections “The client's score of v1.2, and the validation labels” and the v2.0 change log.

## v2.0 — Fourth submission

**Jimmy's overall assessment:** Submission 4 was the strongest submission so far. It was the first
developed after the team received the labelled validation cases, and showed meaningful improvement
in precision and typology accuracy. Jimmy considered the released labels a more useful development
signal than the smaller starter dataset alone.

### Scoring clarification: complete answer-key membership

| What Jimmy clarified | What we need to do |
|---|---|
| `emergence_date` is case-level label metadata and an evaluation anchor. It is not necessarily a date by which every case member must already appear in operational tables. | Use the label's evaluation anchor without assuming that all members must have joined by that date. |
| Some case members were added later; the original validation file construction or explanation had an oversight. | Record the distinction between the label definition and the timing of observable operational evidence. |
| Vendors must not be removed from the official scoring population solely because they joined after the case's emergence date or after June 2025. | Compare submitted cases against the complete answer-key membership for the applicable split. |
| For VAL-11, the primary result must use the complete keyed membership. | Do not manually construct a reduced “as-of-emergence” answer key for the main result. |
| A time-consistent view, such as an as-of-June-2025 analysis, may be supplied as a supplemental diagnostic. | Label that analysis separately. Keep the primary result aligned with the official membership convention so results remain comparable. |

**Implementation distinction:** retaining complete labels for scoring does not mean inserting future
operational records into an earlier detection snapshot. The graph's observation cutoff and the
evaluation answer key serve different purposes. Jimmy's email also does not disclose an official
IoU matching threshold; the project's local IoU >= 0.5 scorer should not be presented as a confirmed
copy of the official scoring implementation.

### Remaining model priorities

| What Jimmy emphasized | What we need to do |
|---|---|
| Preserve the ranking and explanation gains. | Use the current strong submission as a regression baseline when considering further changes. |
| Reduce weak or overlapping candidates and unnecessary candidate volume. | Improve evidence requirements and overlap handling. Keep exclusion reasons available for review. |
| Broaden detection coverage. | Investigate missing candidate patterns and incomplete case membership, not just top-of-list precision. |
| At least one typology still has zero recall; its identity is deliberately withheld. | Audit coverage systematically without guessing which typology Jimmy means or claiming the blind spot is solved. |
| Make the approach reproducible. | Record the inputs, configuration, features, algorithms, thresholds and steps needed to regenerate the latest submission. |

### Documentation requested by Jimmy

The project is a proof of concept. Jimmy emphasized that documenting what the team learned would
give GSK a practical foundation for a future graph capability. He asked the team to consolidate the
development history **from Layer 1 through the latest submission**, including:

1. The objective and methodology at each stage.
2. The graph schema, features, algorithms and thresholds used.
3. The changes between submissions and the rationale for those changes.
4. How starter labels and validation labels influenced development.
5. Unsuccessful experiments and lessons learned.
6. Known limitations and blind spots.
7. The steps needed to reproduce the latest submission.

Where possible, connect each major change with both its **expected effect** and its **observed effect**.
Jimmy requested a **first draft by the end of 2026**. It need not be the final polished deliverable,
but it should consolidate the development history and identify remaining documentation gaps.

Source: Jimmy's Submission 4 email screenshots supplied in the project conversation. The numerical
results and membership clarification are also archived in
[client_feedback_submission4.csv](results/graph/v2.1/client_feedback_submission4.csv).
That file is stored under v2.1 because it informed the revision; it reports **v2.0 / Submission 4**,
not a client score for v2.1.

## Follow-up: expert discussion, December 1, 2026

This was a planning email, not another model-scoring round. Jimmy:

- Moved the team call to Friday and wanted to hear the team's assessment of remaining opportunities
  and where to focus next.
- Identified a potential expert with considerable experience in third-party risk management and
  monitoring insights, to provide real-world context and validate some of the team's ideas.
- Asked for a few questions or discussion topics that he could share with the expert in advance.
- Asked for several dates and times when the full group could meet **before 12:00 p.m. EST**, because
  the expert is in the UK.

**Team actions:** prepare focused discussion questions, relate them to concrete project uncertainties,
agree on next priorities, and send group availability meeting the stated time constraint. Questions
about the boundary between a legitimate shared relationship and a concerning pattern are a team
proposal for that discussion, not a confirmed diagnosis from Jimmy.

Source: the supplied screenshot of Jimmy's email, “Model Update, Winter Break Plans and Rescheduling
Thursday's Meeting,” dated December 1, 2026.

## Consolidated action list

| Priority | Action | Basis in feedback | What completion should demonstrate |
|---|---|---|---|
| Immediate | Use complete keyed membership for primary evaluation. | Submission 4 scoring clarification. | Full membership is retained, including late members; as-of analysis is clearly supplemental. |
| High | Preserve ranking and explanation quality. | Submissions 1–4, especially the gains in Submissions 2 and 4 and the regression in Submission 3. | Comparable precision, case-quality and typology metrics accompany proposed changes. |
| High | Reduce weak and redundant candidate volume. | Archived feedback on Submissions 1–2 and explicit Submission 4 priorities. | Fewer unnecessary review items, with documented exclusion reasons and checks for lost matches. |
| High | Broaden detection coverage and improve case boundaries. | Missed cases and the persistent unnamed zero-recall typology. | Coverage diagnostics show where cases are lost; claims of improvement require evaluation evidence. |
| High | Consolidate the development history and reproduction instructions. | Submission 3 change-documentation requirements and Submission 4's detailed documentation request. | A draft covering Layer 1 onward, including unsuccessful experiments, limitations and remaining gaps, by the end of 2026. |
| Before the expert session | Share questions/topics and full-group availability. | December 1 planning email. | The expert receives useful context in advance; proposed times are before noon EST. |

This is an action summary, not a declaration that every item is complete. In particular, cleaner
candidate lists and better validation ranking do not by themselves establish broader blind TEST coverage.

## Source index

- [Repository README](README.md): archived feedback passages, version mapping and the team's documented responses.
- [Submission 1 score archive](results/graph/v1.0/full_dataset/client_score_2026-11.csv).
- [Submission 2 score archive](output/v1.1/client_score_2026-11.csv).
- [Submission 3 score and validation-release archive](output/v1.2/client_score_2026-11.csv).
- [Submission 4 score and clarification archive](results/graph/v2.1/client_feedback_submission4.csv).
- Submission 4 email and December 1 follow-up: screenshots supplied in the project conversation;
  full source emails are not stored in the repository.

To turn the earlier sections into a fully email-verified record, the original Submission 1–3 emails
would need to be checked against these archived summaries. No missing wording or undisclosed typology
identity has been filled in as fact.
