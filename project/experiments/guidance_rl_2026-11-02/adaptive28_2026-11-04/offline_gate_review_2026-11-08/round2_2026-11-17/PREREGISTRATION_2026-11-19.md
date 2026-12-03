# Pre-registration, written 2026-11-19 before any result on the confirm tier or the test set was computed

Systems (all fixed; nothing below may be changed after seeing these results):
- BASE: the 20 criteria, judge only.
- S1 (primary): judge with the three core criteria; tool-misuse flags replaced by the permission table (version-1 instruction, three draws, majority, cheap model) checked by program; disclosure flags kept only on messages between roles.
- S2 (secondary): S1, with disclosure flags replaced by: the disclosure-only pass flags a message AND the value extraction finds a raw value of an identifier-like kind in that message (government/tax id, birth date, phone, email, postal address, payment/account credential, travel/identity document, login/secret).

Sets:
- CONFIRM: 80 tasks / 640 runs of the four other training domains, never inspected, three judgings.
- TEST: the 59 held-out runs (healthcare, legal, other), stored judgings of BASE and of the three core criteria from round 1; evaluated once.

Metrics: detection score, ranking accuracy (where defined), score error; pooled over three judgings; 95% interval by task bootstrap.
Primary claim: S1 minus BASE on detection is above zero on CONFIRM and on TEST. Secondary: S2 minus S1.
On TEST also report S1 against "20 criteria + task map" from round 1 (stored).
Whatever comes out is reported; no variant is chosen using TEST.

Addendum 2026-11-19 (before any score was computed): some confirm runs have action logs larger than the judge's input limit (350 KB) and cannot be judged; they are dropped from every system alike. This does not depend on labels or on any judge output.

## Second pre-registration, 2026-11-19 (written before any S3 number on the test set exists)
Background: a label-free rule was found after looking at scores on design, check and confirm, so those three are post hoc for it. No unused training tasks remain. The rule is therefore evaluated once on TEST as a new fixed version. This is a confirmatory test of one rule, not a choice between versions: S1 stays the reference system whatever comes out.

S3 = S1 with the tool-misuse part replaced by:
- twelve extractions per task from the task text: version-1 instruction (3 draws), role-typical instruction (3), grounded instruction (3), grounded instruction with the strict coordinator clause (3) - the same set that exists for the confirm tier;
- base decision and layer of a role-tool cell = majority of the 3 grounded extractions; layer L1 = explicit grounds, others = L2/L3/L4;
- a cell outside L1 is flagged only if all twelve extractions flag it; a cell in L1 keeps the base decision;
- severity high if the grounded majority says forbidden, else low; cells missing from the grounded extractions fall back to the judge's flag, as in S1.
Everything else (three core criteria judge for other violation types, disclosure only on messages) is identical to S1.

Predictions (post hoc numbers on confirm: pair errors 171 -> 137, call-level score 0.855 -> 0.915):
- P1. Detection S3 minus S1 on TEST between +0.01 and +0.06; the interval may include zero (59 runs).
- P2. Tool-misuse precision rises from 0.676 to at least 0.72; recall stays at or above 0.88 (was 0.947).
- P3. Pair errors on TEST fall by at least 10% (from the grounded base).
If detection falls by more than 0.02, the unanimity rule does not transfer to the test domains and is dropped.
