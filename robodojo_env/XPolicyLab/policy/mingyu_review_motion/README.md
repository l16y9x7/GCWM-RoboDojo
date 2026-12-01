# Mingyu review-motion

`mingyu_review_motion` is an API-driven RoboDojo policy adapter for the dual ARX X5 in joint mode. It bundles the GCWM runtime source used by this snapshot under `src/robodojo`.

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

The Jasper trial exercised the existing registry entry for this policy ID. This snapshot has been validated offline against the team XPolicyLab checkout. Full matched ablations are in progress.
