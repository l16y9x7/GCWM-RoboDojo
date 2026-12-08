# Evaluation Integrity and Anti-Gaming Protocols

Source: https://robodojo-benchmark.com/leaderboard/protocol?lang=en#what-to-submit

Page date: 2026.11.14

RoboDojo: A Unified Sim-and-Real Benchmark for Comprehensive Evaluation of Generalist Robot Manipulation Policies

The Chinese version was automatically translated by an AI Agent. In case of ambiguity or discrepancy, the English version prevails.

## Overview

Leaderboard Governance. To ensure fair and independent evaluation, AI MMLab Club, a non-profit foundation, maintains the RoboDojo leaderboard. Global academic partners will co-govern and operate it without commercial funding or sponsorship.

Although RoboDojo open-sources the simulation benchmark, official leaderboard publication requires a standardized verification protocol to ensure fairness, reproducibility, and community supervision. RoboDojo uses released public layouts as the primary leaderboard evaluation settings, allowing users to inspect task layouts, reproduce evaluations, and compare methods under a shared protocol. To reduce overfitting, hand-tuning, and leaderboard gaming on public layouts, submitted models are additionally evaluated on hidden verification layouts during official evaluation. These hidden layouts serve as an auxiliary consistency check rather than the primary leaderboard test set.

RoboDojo supports remote evaluation without requiring participants to release checkpoints or source code during private development. Participants can run a remote policy server and communicate with the official RoboDojo evaluation client through the standardized deployment protocol. Submissions may initially appear on the leaderboard as “Pending verification”. Official verification is granted only after the following requirements are met and all required open-source artifacts have been released and passed review:

Read the RoboDojo Detail Description, the canonical task specification for every task.

1. Policies are evaluated through the official RoboDojo online evaluation system.
2. Simulation results are reported over three random seeds with mean and standard deviation, and real-world results cover all three robot embodiments, including ARX X5, Piper, and Piper X.
3. Submitted models pass hidden-layout verification.
4. The evaluated checkpoint, training and deployment code, configuration files, and reproducibility instructions must be released through XPolicyLab within three days of leaderboard listing, subject only to the third-party closed-source foundation-model exception in “Open-Source Artifact for Verified Publication”. Until the complete artifacts have been released and passed review, the submission is marked “Pending verification”.
5. Evaluation videos are released for community inspection.

Participants may still use RoboDojo for private evaluation without releasing code or checkpoints. After leaderboard listing, submissions are marked “Pending verification” and are not considered officially verified until all required open-source artifacts have been released and passed review. In this way, RoboDojo balances flexible remote development with a verified publication protocol that emphasizes reproducible policy performance rather than hand-tuned results on specific released layouts. Additional details of the verification and publication protocol are provided below.

## What to Submit for Evaluation

- Inference code and model weights that follow XPolicyLab standards, submitted via a pull request, a private repository, or directly to us. For a third-party closed-source foundation model accessed through an API, provide callable access for official evaluation and the API disclosures required under “Open-Source Artifact for Verified Publication” instead of its weights.
- Complete local evaluation results, generated using bash robodojo.sh summerize.
- A brief description of your approach and model type(s): Agent, VLA, WAM, LLM, VLM, or IL. Multiple types may be combined.
- A commitment to release all artifacts required by the “Open-Source Artifact for Verified Publication” section within three days of being listed on the leaderboard. The submission is marked “Pending verification” until the complete artifacts have been released and passed review; it becomes officially verified only after artifact review passes and all other evaluation requirements are met. If the complete required artifacts have not been made publicly available by the deadline, we (RoboDojo committee) reserve the right to remove the submission from the leaderboard.

## Leaderboard Publication Details

### Official Remote Evaluation

Policies must be evaluated through the RoboDojo online evaluation system, either by submitting a deployable policy package or by connecting a remote policy server. Both simulation and real-world evaluations are conducted through the official RoboDojo pipeline using released task layouts, standardized scene reset procedure, evaluation protocol, and deployment interface. Reported scores are computed by the official evaluation system rather than self-reported by participants.

We encourage teams to publish their papers or technical reports without waiting for official evaluation to finish. Evaluation queues can sometimes be long, and the RoboDojo team will work to expand compute capacity and improve evaluation throughput as quickly as possible. Publications should clearly distinguish local or preliminary results from completed official results and state when official evaluation or verification is pending. Publishing a paper does not itself grant leaderboard verification; the three-day artifact-release deadline still starts at leaderboard listing, not paper publication.

The RoboDojo Committee reserves the right to continually improve and update the evaluation rules and will publish changes through official channels. Teams whose official evaluation has not yet started, including teams already in the queue, must adapt their submissions to the latest published rules before evaluation begins. Submitting materials or joining the queue does not lock in an earlier version of the rules. If rules change after a team’s official evaluation has started, the Committee will notify the team whether to continue, adjust its submission, or undergo re-evaluation. Teams must neither assume an automatic exemption nor modify the frozen system on their own. Any required adjustment and re-evaluation must follow the Committee’s instructions.

The three-day testing limit applies to all tracks, including the Agent Track, and is measured by the submission’s cumulative actual evaluation runtime. If actual runtime exceeds three days, the RoboDojo Committee reserves the right to decline further evaluation, as prolonged testing can severely block the evaluation queue.

The RoboDojo leaderboard is intended to provide a platform for fair side-by-side comparison and reference. The Committee reserves the right to add an * to submissions, including previously published results, that are found upon review not to comply with the applicable rules, and to explain the specific deviations. This marker discloses compliance and comparability limitations; it does not mean that the approach lacks research or practical value.

### Repeated Simulation and Multi-Embodiment Real-World Evaluation

For simulation, each submitted policy is evaluated under three random seeds to reduce stochastic evaluation noise. Participants may submit either three training-seed checkpoints or one checkpoint evaluated under three evaluation seeds. RoboDojo reports the mean and standard deviation across the three runs.

For real-world evaluation, each policy is evaluated on all three robot embodiments: ARX X5, Piper, and Piper X. RoboDojo reports both per-embodiment and aggregate performance to measure cross-embodiment generalization.

### Hidden Verification

During official evaluation, each submitted model is also evaluated on hidden verification layouts. This set is used to detect overfitting, hand-tuning, or gaming of the released public layouts. If the hidden-layout performance differs significantly from the public-layout performance, the submission is considered invalid and excluded from the official verified leaderboard.

### Open-Source Artifact for Verified Publication

Participants must release the complete evaluation artifact through XPolicyLab within three days of leaderboard listing, including:

- training and deployment code, subject to the third-party foundation-model exception below
- the evaluated checkpoint, subject to the third-party foundation-model exception below
- configuration files
- model loading and inference instructions
- deployment and evaluation instructions under the unified RoboDojo interface

Third-party closed-source foundation models accessed through APIs are permitted, including in Agent submissions. Teams are not required to release those third parties’ foundation-model weights or training code. They must publicly disclose the provider, model identifier, fixed version or snapshot where available, and inference parameters, including sampling, reasoning and tool-call settings. If the provider does not support version pinning, teams must disclose that limitation, record the evaluation dates and available response-version metadata, and explain how consistency across tasks and runs is maintained and how provider changes are detected and handled. A mutable model alias alone does not establish a fixed version; the Committee will review whether the evidence supports a consistent evaluation. The inability to pin an API version does not permit changing the model during evaluation or waive the frozen-system requirement. If a provider-side model version change is detected during evaluation, the team must report it to the Committee, which will decide whether to pause evaluation, require re-evaluation, or decline to recognize the affected results. Disclosure alone does not establish compliance.

This exception applies only to the third-party foundation model. Teams must still release their own training or fine-tuning code and resulting checkpoints or adapters, where applicable, along with deployment code, harnesses, system prompts and prompt templates, tools, configurations, and development and evaluation logs required by this protocol. Serving a team-developed or team-fine-tuned model through an API does not exempt those artifacts. API disclosures and all other required artifacts remain due within three days of leaderboard listing and must pass review before official verification. Credentials and API keys must not be published.

This public-release requirement does not apply during private evaluation. After leaderboard listing, the submission remains marked “Pending verification” until all required artifacts have been released and passed review by the RoboDojo Committee. Releasing the artifacts alone does not grant verification: official verification requires successful artifact review and satisfaction of all other evaluation requirements. The three-day deadline is for releasing the complete artifacts, not for the Committee to finish its review. Releasing the exact evaluated artifact enables community inspection and independent reproduction.

### Model Eligibility and Review

Agent submissions must also comply with the dedicated Agent Track Rules below, in addition to the general model eligibility and review requirements in this section. To be eligible for integration into XPolicyLab as a new community-contributed model and for publication on the official verified RoboDojo leaderboard, a submission must satisfy at least one of the first two criteria below and must also satisfy the third criterion:

1. Architectural or methodological innovation. The model introduces a clear and original innovation in its architecture, representation-learning framework, multimodal-fusion mechanism, decision-making process, action-generation mechanism, or other core modeling components. A model built primarily by combining or adapting existing open-source models, modules, or features may also satisfy this criterion, provided that the integration itself constitutes a principled and technically substantive contribution—for example, a novel fusion mechanism, information-interaction mechanism, or learning formulation—supported by a clear theoretical or methodological rationale and appropriate empirical evidence. Simple module stacking, feature concatenation, or the direct addition of an existing feature alone is not considered sufficient innovation.
2. Distinct data or pre-training methodology. The model adopts a materially different approach to data construction, data curation, supervision, pre-training objectives, or the overall pre-training paradigm compared with established approaches used by existing models in the broader research community.
3. Research disclosure and paper-release commitment. The model team must either have publicly released a research paper or technical report that documents the model’s novelty, technical rationale, and empirical validity, or have a concrete plan and expected timeline for publicly releasing such a paper or report.

Before formally submitting, please consult the RoboDojo Committee at RoboDojoCommittee@gmail.com about your proposed approach to confirm that it complies with the rules and avoid unnecessary development and evaluation costs.

To protect the integrity of the leaderboard and prevent coordinated attempts to manipulate rankings or submit minimally differentiated model variants, we will conduct a rigorous technical review of the submitted code, model checkpoints, configurations, evaluation artifacts, and performance characteristics. We may request additional technical clarification or supporting evidence when necessary.

All tracks, including the Agent Track, prohibit iterative optimization using feedback from rollouts on RoboDojo layouts. This prohibition applies to local and official runs before and during official evaluation: rollout rewards, scores, failures, trajectories, or execution records must not be used for reinforcement learning, parameter tuning, model or version selection, or improvements to prompts, harnesses, tools, or skill libraries. Aggregating feedback across tasks or layouts does not create an exception. Evaluation and reproduction of a fixed system are permitted, but their results must not be used to optimize the submission or select preferred outcomes. Current-episode state and plan adjustments expressly permitted by the Agent Track Rules are not such iterative optimization. Training a general VLA before testing on published official demonstration data as expressly permitted by the Agent Track Rules is not prohibited rollout-feedback iteration; this permission does not include training, tuning, or model selection using feedback from local or official evaluation rollouts.

VLM + end-to-end and Agent approaches are classified by the actual source of action decisions, not merely by the name of the last module through which actions pass. If the executed actions are actually generated from inputs by an end-to-end model, the approach is classified as VLM + end-to-end. If actions are generated by an Agent or determined by action programs it orchestrates, the approach is classified as Agent. Passing already determined actions through a model that only forwards, reformats, or copies them does not change the classification.

For example, during training, a VLM automatically segments task demonstrations into stages, and the stage annotations are used to train a VLA. During testing, the VLM predicts the current stage from observations, and the VLA directly outputs the robot's executed actions conditioned on that stage and the observations. This is classified as VLM + VLA (a VLM + end-to-end approach). Task segmentation or stage prediction by a VLM does not by itself make the approach an Agent approach; classification depends on how the final actions are generated.

Each submission shall represent a single fixed system. It must use identical checkpoints and follow the exact same inference procedure across all tasks.

We do not allow a router that switches between different policies or checkpoints by task. We also do not allow a router that selects, for each task, the policy already known to perform best on that task. Results aggregated in this way will not be accepted as one leaderboard entry.

For submissions whose technical approaches have not yet been publicly disclosed, we reserve the right to conduct internal technical reviews and ongoing compliance oversight. We may request technical documentation, implementation details, code, experimental results, or other supporting materials necessary to assess the claimed novelty and technical validity. The submitting team is expected to cooperate with this review process until the relevant technical work is publicly released.

We (RoboDojo Committee) reserve the right to assess the eligibility of each submission and to reject a submission, withhold its publication on the official leaderboard, or remove an existing leaderboard entry if it does not meet these requirements, fails to provide sufficient supporting evidence, or raises concerns regarding research integrity. We retain sole and final authority to interpret these rules.

## Agent Track Rules

To ensure comparability, reproducibility, and transparency of evaluation results, all RoboDojo Agent Track submissions should comply with the following requirements. Agent Track average scores are calculated from Generalization, Precision, Long-Horizon, and Memory; the Open dimension is not included.

Agent Track rule. The RoboDojo Agent Track is continuing to evolve, with participating teams exploring a wide range of Agent, RSI, and skill-library approaches. Some submissions may deviate from the latest evaluation requirements. An * indicates that the submission has been identified as non-conforming with one or more provisions of the latest Agent Track rules; it is a disclosure of compliance status rather than a comparative performance judgment. For such results, RoboDojo may publicly explain the specific provisions from which they deviate.

### 1. Official Task Specification

The official RoboDojo Detail Description defines each task's objective, completion criteria, operational constraints, terminal state, and randomized variants.

For official evaluation, the only externally supplied task-conditioned natural-language instruction is the official Detail Description for the current task, including the applicable randomized variant when provided. The Agent may also autonomously generate episode-local operation summaries, plans, and tool orchestration at test time from permitted data as specified in Section 2. Generic system and runtime instructions are permitted only when they are identical across tasks and contain no task-specific information.

Scoring tables, score values, and intermediate completion conditions explicitly included in the official Detail Description are permitted. These descriptions must not be supplemented with implementation-level scoring details that are not stated in the official Detail Description.

The scoring implementation remains evaluator-side. Checker code, hidden simulator state, internal evaluator interfaces, and other privileged implementation details must not be exposed to the Agent or used to construct task prompts.

Prohibited additions to task prompts include, but are not limited to:

- Reward-function or checker implementation details not explicitly stated in the official Detail Description, including exact metric definitions, numerical thresholds, geometric tolerances, formulas, or internal decision logic
- Task-specific RSI summaries, distilled knowledge, or experience prepared before testing or retained from other episodes
- Task-specific hints, examples, or workflow instructions prepared before testing; official demonstration data used under Section 2 is permitted
- Preloaded task answers, coordinates, or object identities used as a task-specific solution; this does not prohibit reading permitted demonstration data or deriving targets from current observations, but demonstration trajectories must not be replayed as the current episode's solution
- Any other information outside the official Detail Description and the permitted information and test-time summaries specified in Section 2

### 2. Permitted Information

All information-access restrictions apply to the entire submitted system, including the Agent, harness, tools, sub-agents, VLA/VLM components, memory stores, retrieval systems, and external services. Prohibited information must not influence action selection through any of these components, directly or indirectly.

All reusable components must operate without task-specific prompts, memories, or action programs prepared before testing, or task-specific scoring information beyond the official Detail Description. Episode-local operation summaries, plans, and tool orchestration autonomously generated at test time under this section are permitted. Knowledge learned in the weights of a general VLA through the training permitted below is not, by itself, prohibited precomputed task-specific memory.

Official demonstration data in this protocol means the data published in the RoboDojo-Benchmark/RoboDojo dataset under its data directory: https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/main/data. Other public videos, evaluation replays, or execution logs do not qualify merely because they are public. This permission does not authorize access to hidden evaluator or simulator state.

A general VLA within an Agent submission may be trained or fine-tuned on official demonstration data before testing. Teams must disclose the training data sources and versions or file lists, the training or fine-tuning method, and the resulting checkpoint used for evaluation. Learning task knowledge through this training, or generating actions similar to demonstrations during normal model inference, is not by itself a violation. The checkpoint must be frozen before official evaluation and must not be switched by task. This permission does not authorize precomputed task-specific prompts, workflow scripts, retrieval answer stores, or explicit demonstration-trajectory replay.

In this protocol, test time begins only after the official evaluation system starts the current episode; starting a service or entering an evaluation period does not itself start that episode. Task-related summaries, plans, and tool orchestration may be generated only after that point. During testing, the Agent may use official demonstration data, including videos and action information, to autonomously generate operation summaries, plans, and tool orchestration for use only within the current evaluation episode. This permission is not limited to observations generated by the current episode. It does not permit explicitly reading or retrieving a demonstration action sequence and replaying it as the current episode's solution. Actions generated by normal inference of a VLA trained as permitted above must not be classified as replay solely because they resemble demonstration actions. Interpolation, time scaling, or coordinate transformations of a demonstration trajectory do not circumvent this prohibition; these transformations alone do not constitute replanning actions from current observations.

Except for the general VLA training expressly permitted above, neither humans nor automated systems may prepare task-specific operation summaries, workflow instructions, or derived skills from such data before testing, or preload or cache those results in prompts, memory, retrieval stores, code, or skill libraries. The training permission does not extend to producing such artifacts for the Agent to use. Each episode must autonomously generate its own summaries, plans, and tool orchestration at test time; these outputs must not be reused across episodes or used to update model weights or other frozen submission components.

Subject to these restrictions, the following information, capabilities, and interfaces are permitted:

- Official detailed description of the current task (obs["extra_info"]["detailed_instruction"])
- Standard runtime observations from the current episode, including RGB images, robot proprioceptive state, camera intrinsics and extrinsics, action execution results, and official control signals
- Official demonstration videos and action information, and episode-local operation summaries autonomously generated from permitted data at test time
- General model knowledge and general-purpose control capabilities
- A general skill library that is reusable across multiple tasks
- A general-purpose harness for orchestration, memory, tool use, and control
- General VLA and VLM components for perception, language grounding, planning, and action generation
- Officially provided runtime interfaces

### 3. No Iterative Optimization from Layout Rollout Feedback

All tracks, including the Agent Track, prohibit iterative optimization of submissions using feedback from rollouts on RoboDojo layouts. Before and during official evaluation, whether runs are local or official, their rewards, scores, failures, trajectories, or execution records must not be used for reinforcement learning, parameter tuning, model or version selection, or improvements to prompts, harnesses, tools, or skill libraries. Aggregating feedback across multiple tasks or layouts does not create an exception. Training a general VLA on the published official demonstration dataset under Section 2 is permitted; it does not authorize using feedback from local or official evaluation rollouts to train, tune, or select the model.

Subject to the rollout-feedback prohibition above, teams may develop and improve a fixed, task-agnostic harness, general skills, VLA/VLM components, and model configurations before evaluation, provided that they do not prepare prohibited task-specific prompts, workflow scripts, retrieval answers, or replay trajectories. General VLA training under Section 2 may learn task knowledge in model weights. The same submitted components must be used across tasks, without task-specific checkpoint switching or selection of precomputed task solutions.

Normal closed-loop control within a single episode is permitted: an Agent may observe the current episode, generate summaries, plans, and tool orchestration from the data permitted in Section 2, update its episode-local state and plan, and choose subsequent actions through the official interface. These runtime outputs do not modify the frozen system. They must not change model weights, the submitted prompt policy, harness or tool implementations, or the shared skill library, or influence other episodes.

Evaluation and reproduction of a fixed system, including officially prescribed repeated runs, are permitted, but their results must not be used to iteratively optimize the submission or select preferred outcomes. Adjusting local state and plans using permitted observations and action execution results within the current episode is normal closed-loop control; it does not authorize updates to frozen components, resets or additional episodes for trial-and-error optimization, or influence on other episodes.

Each evaluation episode must begin from the same frozen submitted system state, with fresh episode-local memory. Information generated during one episode must not influence action selection in any other episode, including concurrently running episodes.

The final submission must be frozen before official evaluation. The same submitted prompt policy, harness, model, code, configuration, and general skill library must be used for every evaluated task.

Prohibited forms of task-specific iteration or optimization include, but are not limited to:

- Re-running an individual task to improve its score or select a preferred result
- Modifying the frozen prompt policy, harness, VLA, VLM, model configuration, or shared skill library based on evaluation results; permitted episode-local context and plan updates are not such modifications
- Using task-specific failures, scores, trajectories, or execution records from one episode to construct behavior in another episode
- Routing another episode through task-specific feedback, summaries, or accumulated experience from a previous episode
- Applying a seed-specific or environment-specific exception to the prohibition above

### 4. General Skill Library, Harness, VLA, and VLM Use

The Agent Track encourages general-purpose agent systems rather than task-specific programs. Participating teams may develop and use reusable components across the full task set.

A general component may respond to the current Detail Description, runtime observations, and the demonstration data and test-time summaries permitted in Section 2. It must not use task identity to select prewritten action-output code, precomputed task-specific memory, or a prewritten workflow.

The governing principle is: task identity may determine which official Detail Description and permitted demonstration data are supplied, but it must not select a workflow, memory, code path, or action trajectory prepared before testing. Operation summaries, plans, and tool orchestration must be generated autonomously at test time under Section 2.

Renaming, combining, parameterizing, or changing the storage format of a task-specific solution prepared before testing does not make it a general-purpose capability. This applies to prohibited precomputed solutions represented as text, code, retrieval vectors, skill-library entries, or a model wrapper that merely forwards or copies such solutions. Knowledge learned in a general VLA through the training permitted in Section 2 is not by itself a prohibited precomputed solution, and similar model-generated actions alone are not evidence of a violation. A plan or tool orchestration autonomously generated at test time remains episode-local even if called a skill; it must not be added to the frozen shared skill library.

The following examples illustrate permitted uses of general components and non-compliant practices:

- A general skill library for visual perception, target localization, spatial reasoning, grasping, placing, pushing, inserting, pouring, recovery, and cross-task control
- A general-purpose harness for orchestration, memory management, tool use, state tracking, and action execution
- VLA components for mapping visual and language observations to reusable action representations
- VLM components for visual understanding, language grounding, scene interpretation, and task-agnostic planning
- Reusable interfaces that allow these components to work across the full task set
- Preparing a complete operating procedure for a single task before testing is not compliant
- Preparing a task-specific action sequence, waypoint set, or trajectory for explicit replay is not compliant; explicitly reading or retrieving and replaying demonstration actions as the current episode's solution is prohibited, but similarity of actions generated by normal VLA inference is not by itself a violation
- A task-specific action script or controller prepared before testing is not compliant. A plan or tool orchestration autonomously generated during the current episode may invoke the frozen general-purpose tools under Section 2
- Selecting prewritten task-specific action-output code using the task name, task_id, seed, layout, or object identity is not compliant
- Switching VLA policies or checkpoints by task, including selecting a checkpoint trained specifically for each task, is not compliant
- Wrapping a prewritten single-task trajectory program with an LLM, VLA, VLM, or harness is not compliant
- Packaging a single-task workflow prepared before testing as a skill, lesson, recipe, memory, or knowledge artifact is not compliant
- Feeding task-specific scores, failures, summaries, plans, or trajectories from one episode into another episode is not compliant

### 5. Open Development and Evaluation Logs

Participating teams must publicly release development and evaluation logs associated with the final submitted system.

Open logs are for transparency and reproducibility. Logs from development or other episodes must not provide task-specific prompt content, memory, summaries, or action guidance during evaluation. The current episode may use its own permitted observations, action execution records, and runtime outputs under Sections 2 and 3.

Failure to provide open-source logs associated with the final submission may affect the submission's eligibility for official verification and leaderboard endorsement.

Public logs must not disclose hidden simulator ground truth, hidden scene states, privileged metadata, internal evaluator states, hidden evaluation answers, or information obtained through privileged simulation interfaces. Logs may record permitted demonstration inputs, episode-local summaries, plans, tool calls, and actually executed actions and trajectories for review. Recording these artifacts does not authorize using them as precomputed solutions or reusing them in other episodes.

The public logs should cover the following:

- Versions of the harness, VLA, VLM, model, API, code, and configuration
- Changes to the general skill library and task-agnostic components
- Development data sources and general evaluation procedures
- Aggregate observations, scores, and failure analyses
- Official evaluation records and execution results
- The relationship between the final submitted version and the recorded development history

### 6. Observation and Execution Boundaries

The Agent may use only the official Detail Description supplied for the current task, official observations provided during the current episode, the official demonstration data and episode-local test-time summaries, plans, and tool orchestration permitted in Section 2, computations derived from permitted inputs, officially permitted standard interfaces, runtime action execution results available through the official interface, and compliant general skills or other task-agnostic components.

The fact that the evaluation infrastructure reads seeds, layouts, or internal state for scheduling, logging, or reproducibility does not authorize the Agent to use that information to select actions.

Actions must be executed through the official interface and must consume evaluation steps normally. No human may provide task-conditioned guidance, select actions, or modify decision-making components during an official evaluation run.

Prohibited information sources and actions include, but are not limited to:

- Additional task-specific prompt text or memory prepared before testing or retained from other episodes; episode-local test-time summaries, plans, and tool orchestration under Section 2 are permitted
- Internal simulator ground truth
- Undisclosed object positions, poses, or states
- Hidden metadata
- Internal evaluator or checker states
- Evaluation answers
- Information obtained through privileged simulation interfaces
- Resetting the environment independently
- Restoring or expanding the action budget
- Modifying the environment, evaluator, or checker
- Fabricating success
- Selectively reporting successful retries
- Bypassing official termination conditions
- Writing test answers or trajectories back into shared knowledge in a way that affects subsequent episodes

### 7. Submission and Disclosure Requirements

Unless otherwise agreed, official evaluation will use a default concurrency configuration of 3 × 8 × 1.

The three-day testing limit applies to all tracks, including the Agent Track, and is measured by the submission’s cumulative actual evaluation runtime. If actual runtime exceeds three days, the RoboDojo Committee reserves the right to decline further evaluation, as prolonged testing can severely block the evaluation queue.

Third-party closed-source foundation-model APIs are permitted under the protocol’s Open-Source Artifact for Verified Publication exception. Disclose the provider, model identifier, fixed version where available and inference parameters; if version pinning is unavailable, disclose the limitation and explain and document evaluation consistency. The exception does not cover the team’s own harness, prompts, tools, configurations, required logs, or its own training or fine-tuning artifacts.

Participating teams must provide the following materials for official evaluation and review:

- An API that remains continuously and reliably callable during official evaluation
- The corresponding model identifier, version information, or checkpoint
- Source code and configuration files
- The dependency environment and reproducible execution instructions
- The fixed harness, tools, memory, and context-assembly procedures, demonstrating that task-conditioned instructions come only from the official Detail Description and compliant episode-local summaries, plans, and tool orchestration generated at test time, including the demonstration data sources and when these runtime outputs are generated
- A description and inventory of the general skill library
- For a general VLA trained on official demonstrations: training data sources and versions or file lists, the training or fine-tuning method, and the exact checkpoint used for evaluation; publication follows the protocol requirements for open-source artifacts
- Open development and evaluation logs
- External models, services, and task-related resources
- Execution records and supporting materials corresponding to the official evaluation

### 8. Leaderboard Display and Official Endorsement

The RoboDojo leaderboard is intended to provide a platform for fair side-by-side comparison and reference. The Committee reserves the right to add an * to submissions, including previously published results, that are found upon review not to comply with the applicable rules, and to explain the specific deviations. This marker discloses compliance and comparability limitations; it does not mean that the approach lacks research or practical value.

The RoboDojo Committee reserves the right to review submitted code, configurations, runtime logs, APIs, and evaluation records, and to determine the display and official recognition of evaluation results based on compliance with this protocol. The Committee reserves the right to take the following actions:

- Mark the leaderboard entry with an *
- Publicly explain the specific provisions from which the submission deviates
- Display the evaluation result separately
- Decline to treat the result as a fully compliant official Agent Track result

### 9. Protocol Updates

This protocol is maintained and versioned by the RoboDojo Committee.

If a published leaderboard entry is found, upon review, to be inconsistent with the latest version, the RoboDojo Committee reserves the right to update its status under the current protocol and publicly explain the specific deviations.

The RoboDojo Committee reserves the right to update this protocol based on evaluation practice, community feedback, and developments in the field, and retains final authority to interpret this protocol. All updates will be published through official channels, and the latest version will take precedence.

The RoboDojo Committee reserves the right to continually improve and update the evaluation rules and will publish changes through official channels. Teams whose official evaluation has not yet started, including teams already in the queue, must adapt their submissions to the latest published rules before evaluation begins. Submitting materials or joining the queue does not lock in an earlier version of the rules. If rules change after a team’s official evaluation has started, the Committee will notify the team whether to continue, adjust its submission, or undergo re-evaluation. Teams must neither assume an automatic exemption nor modify the frozen system on their own. Any required adjustment and re-evaluation must follow the Committee’s instructions.
