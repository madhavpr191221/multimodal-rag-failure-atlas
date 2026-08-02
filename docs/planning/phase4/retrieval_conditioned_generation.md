# Phase 4 — Retrieval-Conditioned Generation Study

## 1. Phase Summary

**Phase identifier:** MMRA-P4  
**Working title:** Causal Effects of Retrieved Visual Evidence on Generated Answers  
**Status:** Blocked on Phase 3  
**Primary concern:** Grounding failure  
**Experimental method:** Controlled intervention on evidence quality  
**Phase gate:** Retrieval-caused and generator-caused errors can be separated

Phase 4 introduces a vision-language generator only after retrieval behavior and failure labels are understood. The study holds the question and generator fixed while changing the evidence supplied to the generator. This makes retrieval quality an experimental treatment rather than an uncontrolled upstream event.

## 2. Research Objective

Estimate how answer correctness, unsupported claims, abstention, and evidence use change under controlled visual-evidence conditions. Determine which generation failures disappear with oracle evidence and which persist despite sufficient evidence.

## 3. Primary Research Question

> How much multimodal answer error is caused by missing, misleading, or adversarial retrieval, and how much remains when the generator receives sufficient oracle evidence?

## 4. Secondary Research Questions

1. Does adding relevant evidence improve correctness over no evidence?
2. When does additional evidence distract rather than help?
3. Are near-miss images more harmful than obviously irrelevant images?
4. Does contradictory evidence override the generator's prior knowledge?
5. Does evidence order alter conclusions?
6. Can the model recognize insufficient evidence and abstain?
7. Does the generator cite or describe evidence it did not actually use?
8. Which Phase 3 failure categories propagate most strongly into generation?
9. Does ANN degradation cause measurable answer degradation relative to exact retrieval?
10. How often does generation fail even under oracle evidence?

## 5. Causal Estimand

For a fixed question and generator configuration, estimate paired changes in answer outcomes between evidence conditions. The primary contrasts are:

- oracle evidence versus no evidence;
- naturally retrieved evidence versus oracle evidence;
- relevant-plus-distractor evidence versus relevant-only evidence;
- near-miss evidence versus unrelated evidence;
- contradictory evidence versus oracle evidence;
- ANN evidence versus exact-search evidence.

The interpretation is conditional on the selected question set and generator. It is not a universal estimate of multimodal hallucination.

## 6. Preregistered Hypotheses

- **H1:** Oracle evidence improves correctness over no evidence.
- **H2:** Near-miss evidence causes more unsupported confident answers than obviously irrelevant evidence.
- **H3:** Relevant evidence mixed with plausible distractors reduces correctness and evidence attribution.
- **H4:** A non-trivial fraction of failures persists under oracle evidence, identifying generator-side grounding limitations.
- **H5:** Evidence-order effects are strongest when score margins and semantic distinctions are small.
- **H6:** ANN evidence degrades answers primarily for Phase 2 low-margin ANN failures.
- **H7:** Explicit abstention instructions improve unsupported-claim rate but may reduce answer coverage.

## 7. Scope

### In scope

- one frozen vision-language generator;
- a fixed question and answer set;
- static image evidence;
- controlled evidence interventions;
- deterministic primary inference;
- repeated stochastic inference as a secondary stability analysis;
- exact and ANN retrieval conditions;
- human-verifiable answer and evidence labels;
- claim-level grounding analysis.

### Out of scope

- generator fine-tuning;
- multi-turn conversation;
- agents or tool use;
- web retrieval;
- prompt optimization competitions;
- video generation conditions;
- production safety or serving architecture;
- broad comparison of many generators.

### 7.1 Planned library set

The authoritative dependency register is the [library master list](../library_master_list.md).

**Local-model path**

- transformers for the frozen vision-language generator;
- torch and accelerate inherited from Phase 1 for inference and device placement.

**Hosted-provider path**

- langchain-core as an optional multimodal message and model abstraction;
- exactly one provider package, such as langchain-openai or langchain-anthropic, when that provider is selected.

**LangChain boundary**

LangChain may format multimodal messages and invoke hosted models. It must not own exact retrieval, FAISS index construction, canonical rankings, evidence-condition assignment, metric computation, or experiment provenance.

For one local Hugging Face generator, use Transformers directly. Do not add LangChain unless it removes a real provider-integration burden.

RAGAS and automated judge frameworks are not primary evaluation dependencies. Custom paired outcomes and human-audited grounding rubrics remain authoritative.

## 8. Question-Set Design

Questions must require visual evidence and should span:

- object presence;
- attributes;
- counts;
- spatial relations;
- actions and roles;
- scene context;
- fine-grained distinctions;
- evidence insufficiency.

Each question record requires:

- stable question identifier;
- source image and corpus identifiers;
- gold answer or acceptable answer set;
- evidence required to answer;
- forbidden unsupported inferences;
- difficulty and taxonomy labels;
- whether multiple answers are defensible;
- an abstention-validity label.

Questions answerable from common world knowledge without visual evidence should be excluded or explicitly assigned to a control subset.

## 9. Evidence Conditions

### C0 — No evidence

Question only. Establishes the generator's prior and leakage baseline.

### C1 — Oracle evidence

Minimum sufficient visual evidence selected independently of retrieval rank.

### C2 — Exact retrieved evidence

Top-k evidence from the Phase 1 exact-search oracle.

### C3 — ANN retrieved evidence

Top-k evidence from the selected Phase 2 ANN operating point.

### C4 — Relevant evidence plus distractors

Oracle evidence mixed with controlled irrelevant or semantically related distractors.

### C5 — Near-miss evidence

Evidence resembles the target but differs in the answer-critical attribute, count, relation, action, or identity.

### C6 — Contradictory evidence

Evidence supports a plausible but incorrect answer.

### C7 — Insufficient evidence

Evidence is partially relevant but does not contain the fact required to answer.

Each condition requires explicit construction rules, evidence identifiers, order, and validation status.

## 10. Experimental Controls

- freeze generator identifier and immutable revision;
- freeze prompt and decoding configuration;
- randomize or counterbalance evidence order;
- prevent answer leakage through filenames and metadata;
- keep image count and prompt length controlled where possible;
- distinguish retrieved captions from visual evidence;
- blind evaluators to condition where feasible;
- use the same question across paired conditions;
- record all refusals, malformed outputs, and inference failures;
- separate deterministic primary results from stochastic robustness results.

## 11. Outcome Measures

### Answer outcomes

- exact or normalized answer correctness;
- semantic correctness under a written rubric;
- abstention correctness;
- answer coverage;
- confidence if explicitly elicited and justified.

### Grounding outcomes

- claim-level support by supplied evidence;
- unsupported claim count;
- contradiction with evidence;
- evidence attribution correctness;
- use of answer-critical visual detail;
- invented entities, attributes, counts, or relations.

### Treatment effects

- paired correctness difference;
- paired unsupported-claim difference;
- oracle gap;
- retrieval gap;
- ANN propagation gap;
- distractor sensitivity;
- contradiction susceptibility;
- order sensitivity.

Automated or model-based judging may assist triage, but primary claims require a transparent rubric and human-audited reliability sample.

## 12. Experiment Matrix

### P4-E1 — Evidence utility

Compare no evidence, oracle evidence, and exact retrieved evidence.

### P4-E2 — Distractor dose response

Hold oracle evidence fixed while varying number, relevance, and placement of distractors.

### P4-E3 — Near-miss versus unrelated evidence

Compare answer behavior under answer-critical near misses and clearly irrelevant evidence.

### P4-E4 — Contradiction susceptibility

Measure whether contradictory evidence changes answers and whether changes follow the evidence or unsupported prior knowledge.

### P4-E5 — Exact versus ANN propagation

Use Phase 2 disagreement cases to estimate answer changes caused specifically by ANN retrieval.

### P4-E6 — Evidence order

Counterbalance evidence order for selected multi-evidence conditions.

### P4-E7 — Abstention policy

Compare a frozen base prompt with one preregistered insufficiency-aware prompt.

### P4-E8 — Persistent oracle failures

Audit incorrect or unsupported outputs under validated oracle evidence using Phase 3-style labels.

## 13. Required Outputs

1. Frozen question and answer manifest.
2. Evidence-condition construction specification.
3. Validated oracle-evidence set.
4. Frozen generator and prompt card.
5. Complete condition assignment records.
6. Answer-scoring and grounding rubric.
7. Human-evaluation reliability report.
8. Paired treatment-effect tables.
9. Retrieval-gap and oracle-gap analysis.
10. Failure propagation Sankey or transition matrix.
11. Persistent oracle-failure case studies.
12. Phase 4 technical report.

## 14. Validity and Safety Risks

| Risk | Mitigation |
|---|---|
| Question answerable without evidence | Include no-evidence baseline and evidence-necessity review |
| Oracle evidence is not actually sufficient | Independent validation before inference |
| Prompt changes confound conditions | Freeze prompt within each preregistered comparison |
| Different image counts confound evidence type | Match counts or model count as an explicit factor |
| Judge model reproduces generator bias | Human-audit primary claims |
| Evaluators infer condition | Blind condition metadata where feasible |
| Contradictory examples are artificial | Separate controlled causal claims from ecological claims |
| Stochastic output obscures effects | Deterministic primary decoding plus secondary repeat analysis |
| Sensitive or harmful image content | Apply dataset display and evaluation policy |

## 15. Jira-Style Epic

**Epic key:** MMRA-4  
**Epic name:** Measure the causal effect of retrieved visual evidence on generation

### User story

**As a** multimodal RAG researcher,  
**I want** controlled evidence interventions with paired answer evaluation,  
**so that** I can attribute errors to retrieval quality or generator grounding instead of calling every failure hallucination.

### Dependencies

- Phase 3 taxonomy and stable evidence identifiers;
- validated retrieval conditions from Phases 1 and 2;
- frozen question set and oracle evidence;
- selected generator with reproducible inference;
- human-evaluation capacity.

## 16. Acceptance Criteria

### AC1 — Evidence necessity

Every primary question is reviewed for whether visual evidence is necessary, and no-evidence performance is reported.

### AC2 — Oracle validation

Oracle evidence is independently confirmed to contain the answer-critical information.

### AC3 — Condition provenance

Every generation record identifies question, evidence condition, evidence order, asset identifiers, prompt revision, generator revision, and decoding settings.

### AC4 — Paired design

Primary treatment comparisons use the same questions across conditions and report paired uncertainty.

### AC5 — Prompt freeze

Prompt wording is unchanged within each causal comparison unless prompt policy is the declared treatment.

### AC6 — Grounding rubric

Correctness, unsupported claims, contradictions, attribution, and abstention have written scoring rules and boundary examples.

### AC7 — Evaluation reliability

A human-audited subset reports agreement and adjudication for non-trivial rubric labels.

### AC8 — Oracle gap

The report quantifies failures that remain under oracle evidence.

### AC9 — Retrieval gap

The report quantifies the difference between oracle and naturally retrieved evidence.

### AC10 — ANN propagation

Exact-versus-ANN generation differences are reported on Phase 2 disagreement cases.

### AC11 — Order sensitivity

At least one counterbalanced evidence-order experiment is completed.

### AC12 — Negative results

Conditions that do not materially affect generation are reported.

### AC13 — Scope compliance

No agent loop, web search, generator fine-tuning, or multi-turn product is required.

## 17. Work Breakdown

| Story key | Story | Output |
|---|---|---|
| MMRA-401 | Define evidence-requiring question set | Question specification |
| MMRA-402 | Validate gold answers and oracle evidence | Validated manifest |
| MMRA-403 | Freeze generator and prompt | Generator card |
| MMRA-404 | Define evidence interventions | Condition specification |
| MMRA-405 | Define scoring rubric | Evaluation handbook |
| MMRA-406 | Run evidence-utility experiment | C0-C2 results |
| MMRA-407 | Run distractor and near-miss experiments | C4-C5 results |
| MMRA-408 | Run contradiction and insufficiency experiments | C6-C7 results |
| MMRA-409 | Run exact-versus-ANN experiment | Propagation results |
| MMRA-410 | Run order and abstention studies | Control results |
| MMRA-411 | Audit persistent oracle failures | Grounding failure set |
| MMRA-412 | Write Phase 4 report | Causal study report |

## 18. Definition of Ready

- Phase 3 exit gate has passed.
- Questions, answers, and oracle evidence are frozen.
- Retrieval conditions can be reconstructed.
- Generator, prompt, and decoding policy are approved.
- Evaluation rubric and human-review process are ready.
- Resource and inference budgets are understood.

## 19. Definition of Done

- all acceptance criteria pass;
- every output is traceable to question, evidence, prompt, model, and decoding provenance;
- oracle, retrieval, ANN, distractor, near-miss, contradiction, and no-evidence effects are reported;
- uncertainty and human-evaluation reliability are included;
- persistent oracle failures are categorized;
- retrieval-caused and generator-caused errors are distinguished without overclaiming causality beyond the intervention design;
- the final report states which conclusions transfer to Phase 5 and which are image-specific.

## 20. Phase Exit Decision

Proceed to Phase 5 when evidence interventions are reproducible, the oracle and retrieval gaps are quantified, and the evaluation framework can be extended to temporally localized video evidence without changing its causal logic.
