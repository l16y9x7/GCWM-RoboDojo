#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec /home/skylar/miniconda3/envs/pyrualean/bin/python -B -c "import sys; sys.path[:0]=['/data4/robodojo/GCWM-RoboDojo/robodojo_env','/data4/robodojo/GCWM-RoboDojo/robodojo_env/XPolicyLab']; from XPolicyLab.policy.mingyu_parent22_shared.model import Model, _shared_sam3; assert Model({}).bridge; assert _shared_sam3().api_url"
