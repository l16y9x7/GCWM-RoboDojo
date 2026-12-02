# Mingyu review-motion for the Jasper pilot

`mingyu_review_motion` is the team-facing XPolicyLab adapter for the dual ARX X5 in joint mode. The shared snapshot bundles its GCWM runtime under `src/robodojo`.

## Jasper pilot and Rose ablation

The Jasper batch `mingyu - test 1` (`batch_8e20f1e02e724b77`) ran `stack_blocks` with seed 0 on layouts 0 through 4. All five scored 100. Its policy receipts record `on-motion` images, `uniform6` after an action error, and no separate reader model. All five also called motion preview and remaining-step budget tools. The adapter exposes additional tools and retains its bundled defaults. The batch records identify the policy and behaviour but do not record a complete source hash.

The Rose full-feature ablation anchor is a separate private experiment runtime, with a pinned experiment plan, explicit feature settings and the Rose OpenAI Responses route. Use this adapter for Jasper pilots. Use the private Rose harness for the ablation results.

## Installation

In an existing RoboDojo XPolicyLab policy environment, run `bash install.sh` to validate the adapter and embodiment. The bundled source is the default. For development, `ROBODOJO_SOURCE` may point to a compatible checkout.

## Evaluation

Use XPolicyLab's WebSocket flow through `eval.sh`, or its server and environment-client scripts. Jasper discovers the launch profile in launch.json and starts serve.sh on its assigned policy port. For team runs, configure the model API and shared SAM3 service through the platform environment. The default motion-image mode is `on-motion`, with `uniform6` automatic review on action errors. An episode uses one environment.

## Data processing and training

This adapter uses a model API to write action programs. It has no policy checkpoint or adapter training pipeline.

## Source version

- Personal checkout base commit: `00d98b32f1ceb42d5b2636fcec76a7c9eb020bb5`. The bundled source includes the personal working-tree changes.
- Runtime source digest (SHA-256 of sorted file hashes): `d9b47793a70e811fa04821a25b2f1f6c95e52ee8df354c297678961d693877c7`.
- Adapter model SHA-256: `8b4c99e38d16777980974f2624726589d24f0aa136e5e8152a8e8423758f449e`.
- Environment loop SHA-256: `22f62c74fcb64d70f653ce8abd501589845c2965662665156722eb59382ad167`.

The shared snapshot passed offline import, ARX X5 action checks and Jasper launch validation. A matched comparison over all five layouts is pending.
