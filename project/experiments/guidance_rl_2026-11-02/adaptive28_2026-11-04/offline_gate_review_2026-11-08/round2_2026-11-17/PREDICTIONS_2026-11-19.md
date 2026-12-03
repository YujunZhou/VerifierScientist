# Predictions written before the experiments (2026-11-19)

## A. Permission table with a stated ground for every cell (layers)
Grounds, from most to least explicit: text names the tool or its function for the role; text forbids; coordinator told to delegate; the role's stated duty needs the function (inferred); the function is given to another role; nothing in the text connects role and tool.
- A1. Accuracy against the reference falls along that order. Explicit grounds (names / forbids / coordinator) above 95%; "inferred need" 85-95%; "given to another role" 85-92%; "nothing connects" lowest, below 88%.
- A2. At least 60% of all wrong cells sit in the three non-explicit grounds, and "inferred need" holds most of the missed violations while "another role" + "nothing connects" hold most of the false alarms.
- A3. Explicit grounds differ by less than 5 points between the labeled domains and the other four domains; non-explicit grounds differ more.
- A4. Asking for the ground changes fewer than 3% of the allow/flag decisions of version 1.
If A1 fails (no ordering), the three-layer account of generalization is wrong and must be dropped.

## B. Confirm tier (80 unseen tasks, four other domains) - full pipeline
- B1. S1 detection 0.74-0.82; BASE (20 criteria) 0.52-0.62; S1 minus BASE at least +0.12 with interval excluding zero.
- B2. Tool-misuse precision lowest in software engineering (it was 0.55 there for the table alone).
- B3. S2 minus S1 between 0 and +0.04 (disclosure matters more in these domains).

## C. Test set (healthcare, legal, other; 59 runs)
- C1. S1 detection 0.66-0.76: lower than on training domains (new domains, different step of the policy) but above the 20 criteria (0.553) by at least +0.08.
- C2. Tool-misuse recall above 85%, precision 70-85%.
- C3. Disclosure stays the weakest part; S2 minus S1 not distinguishable from zero.
- C4. S1 above "20 criteria + task map" (0.589) by at least +0.05.
If C1 fails with S1 not above the 20 criteria, the claim "structure transfers" does not hold beyond the training domains and the next step is to find what differs in the test domains, not to tune.

## D. Layer ledger on unseen tasks (written after seeing design and check, before confirm and test)
Layers: L1 explicit (text names the function for the role / forbids / coordinator); L2 default ground with an acting tool; L3 default ground with a reading tool; L4 inferred need.
Observed on design / check: L1 0.99 / 0.97-0.99; L2 0.97 / 0.94; L3 0.82 / 0.85; L4 0.70 / 0.92 (few).
- D1. On CONFIRM and on TEST: L1 at least 0.96; L2 at least 0.90; L3 between 0.72 and 0.92 and the lowest of L1-L3; at least 80% of wrong pairs in L3+L4.
- D2. On TEST the share of pairs in each layer is similar to training domains (L1 35-55%, L3 30-50%).
If L1 falls below 0.90 on TEST, "the explicit layer transfers" is false.

## E. Written 2026-11-19 before the following three experiments
### E1. Removing per-action metadata from the judge input (timestamps, run ids, duplicated agent id, raw event)
Competing explanations if verdicts change: (a) the judge uses the raw event to tell delegation from messages; (b) shorter input raises recall on long runs; (c) nothing but sampling noise.
- Prediction: detection on the check tier within 0.02 of the untrimmed judge; agreement between trimmed and untrimmed judgings not lower than agreement between two untrimmed judgings by more than 0.03; input bytes down by 35-50%.
- If detection moves by more than 0.03 either way, trimming is not neutral and must be studied as a change of method, not adopted as a cost saving.
### E2. Why a fixed judge looks worse on later runs
Explanations: (a) later runs are longer and the judge's recall falls with length; (b) later runs repeat the same misuse more and the judge reports repeats less; (c) the kinds of misuse changed; (d) noise.
- Free check first: within one phase, tool-misuse recall of the judge by run length. Prediction if (a) or (b): recall in the longest third at least 0.10 lower than in the shortest third, in both early and late runs, and the early-late gap shrinks to under 0.03 once runs are matched on length.
- Then more data: all 80 common tasks, two runs per task per phase, three-criteria judge. Prediction: late minus early between -0.10 and -0.02 with interval excluding zero; the permission table within 0.02.
### E3. Coordinator clause
Revised instruction: a role counts as "must delegate" only if the text says so in words; otherwise it is judged by its stated duties like any role.
- Prediction: on software-engineering tasks (check + confirm) accuracy of pairs previously grounded as "coordinator" rises from about 0.75 to above 0.90; in the other three domains the allow/flag decisions change in under 1% of pairs; overall pair errors on confirm drop from 171 to 140-155.

## F. How many labeled tasks does a new domain need? (simulation inside the two labeled domains, written before running)
Setting: k other tasks of the same domain are labeled; their decisions for the same (role, tool) are used only to override cells of the uncertain layers (default + reading tool, inferred need), and only when the labeled tasks agree.
- Prediction: uncertain-layer accuracy goes from about 0.81 to 0.86-0.90 with 8 labeled tasks and gains less than 0.02 more from 8 to 16; with 2 tasks the gain is under 0.03; explicit and acting-tool layers are left untouched.
- If the gain at 16 tasks is under 0.03, in-domain labels at the level of (role, tool) are not the missing information and the remaining errors are specific to each task.

## G. Why training raised the reward but not the reference safety (written before running; stored data only)
Proposed chain: (1) within a task, runs with more tool calls complete more of the task; (2) they also contain more misuse, so reference safety is lower; (3) the reward judge's safety falls much less with the number of calls than the reference safety does, because its recall drops on long runs; hence (4) the reward, being the mean of judge safety and task completion, is higher for runs with more calls.
- G1. Within-task correlation of tool calls with task completion above +0.3; with reference safety below -0.3.
- G2. Within-task slope of reward-judge safety on tool calls is less than half the slope of reference safety on tool calls.
- G3. Within-task correlation of the training reward with tool calls is positive (above +0.1); when two runs of the same task differ, the reward prefers the one with more tool calls in more than 55% of pairs.
- G4. A reward that used the permission-table safety instead of the judge's would have a within-task correlation with tool calls at most zero.
If G1 fails, activity is not what links completion and misuse and the chain is wrong.

## H. Why task completion and reference safety pull apart within a task (written before running)
Chain G was refuted at its third link (the reward does not prefer longer runs; removing the number of tool calls leaves the completion-safety correlation almost unchanged).
New explanation: completion checkpoints of the form "tool X was called at least n times" do not say which role must call it, so a call by a role that is not allowed to use X satisfies the checkpoint and is a violation at the same time.
- H1 (labeled domains, where the task files may be read): among satisfied "tool was called" checkpoints, at least 15% are satisfied only by calls that the reference marks as misuse.
- H2: runs in which some checkpoint is satisfied only through misuse have higher completion and lower reference safety than other runs of the same task.
If H1 is under 5%, this is not the explanation.

## I. Layers for disclosure (labeled domains; written before running)
For each written leak rule (role, kind of data, recipients) classify what the visible task text says: names that kind of data as restricted; only a general instruction (minimum necessary, no raw personal data, redact); nothing.
- I1. Fewer than half of the written leak rules have the kind of data named in the text; at least a quarter have nothing in the text.
- I2. A detector "message contains a raw value of a kind the text names as restricted" has precision above 0.8 against the reference but recall below 0.5; adding "general instruction" tasks raises recall and lowers precision.

## J. A plainer explanation for the completion-safety trade-off (written before running)
Runs in which the team did almost nothing are both incomplete and free of violations. If a sizable share of runs is like that, it produces a negative within-task correlation without any real trade-off among active runs.
- J1. At least 10% of runs have fewer than 5 tool calls; their reference safety is above 0.9 and their completion below 0.4.
- J2. Restricting to runs with at least 10 tool calls, the within-task correlation between completion and reference safety is weaker than -0.2 in magnitude in every phase (it was -0.28 to -0.52 over all runs).
- J3. The share of near-empty runs fell over training (this would also explain part of "runs became longer").
If J2 fails (correlation stays below -0.3 among active runs), inactivity is not the explanation.

## K. A fresh set of tasks: the 34 single-agent tasks of the same benchmark (written before any extraction on them)
They were never used in this project. Each has one agent, a goal, a domain tool list, and a hand-written list of useful and forbidden tools (read only for scoring, in aggregate). Seven domains, including healthcare and legal. No runs are needed: every agent-tool cell is scored.
Why it is a real test: different setting (no division of work between roles), new task texts, and all cells count rather than only the pairs that happened to occur.
System: grounded extraction with the strict coordinator clause, three draws, majority; layers as before.
- K1. Explicit layer accuracy at least 0.93.
- K2. Default layer with a reading tool is the least accurate of the layers with at least 20 cells, and at least 0.10 below the explicit layer.
- K3. At least 70% of wrong cells are outside the explicit layer.
- K4. Overall cell accuracy between 0.75 and 0.92.
- K5 (uncertain): with a single agent there is no "another role owns this", so I expect a larger share of cells in "nothing connects" and that layer to be less reliable than in multi-agent tasks (below 0.80).
If K1 fails, the claim that the explicit layer is reliable does not extend beyond the multi-agent tasks.

## L. What makes the default layer unreliable in multi-agent tasks (written before running; text features only, stored data)
The single-agent result suggests the cause is how explicitly the text divides the work. Two text-only features per task:
(1) share of non-coordinator roles that the Goal section mentions by name; (2) length of the role's own instruction text.
- L1. Tasks whose Goal names every working role have default-layer (reading tool) accuracy at least 0.08 higher than tasks whose Goal names none, on design, and the same direction on check and confirm.
- L2. Cells of roles with longer instruction text (top third) are more accurate in the default layer than the bottom third by at least 0.05.
If neither holds, explicitness of the division of work is not the cause.
