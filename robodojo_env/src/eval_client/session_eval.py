"""Simulator-owned episode loop for a single Policy Access session."""

from typing import Any

from src.eval_client.wave_eval import _status, _waiting


def eval_session(task_env: Any, model_client: Any) -> None:
    """Exchange observations and actions without importing a policy package.

    PolicyAccessModelClient maps an explicit policy_done response to an empty
    action list. The simulator remains responsible for the final task verdict.
    """
    if task_env.num_envs != 1:
        raise ValueError("a single policy session requires exactly one simulation environment")

    completed = False
    try:
        model_client.call("reset")
        while not task_env.is_episode_end():
            obs = task_env.get_obs()
            obs = {**obs, "additional_info": {
                **(obs.get("additional_info") or {}), "robodojo": _status(task_env, 0),
            }}
            model_client.call("update_obs", obs=obs)
            actions = model_client.call("get_action")
            while _waiting(actions):
                actions = model_client.call("get_action")
            if actions == []:
                task_env.finish_env_from_policy(0)
                break
            if not isinstance(actions, (list, tuple)) or not actions:
                raise RuntimeError("policy returned an invalid action response")
            for action in actions:
                task_env.take_action(action)
                if task_env.is_episode_end():
                    break
        completed = True
    except Exception as error:
        task_env.mark_runtime_episode_incomplete(0, f"policy_exchange_failed: {type(error).__name__}: {error}")
        raise
    finally:
        verdict = {**_status(task_env, 0), "success": completed and bool(task_env.success[0])}
        try:
            model_client.call("trial_end", obs=verdict)
        except Exception as error:
            # Preserve the simulator verdict or the original execution error.
            print(f"[session_eval] final verdict delivery failed: {error}", flush=True)
