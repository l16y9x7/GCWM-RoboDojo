# eugene_action_verify_261204

This policy extends the RGB camera and mask alignment policy with episode-local visual checks. The public API is robo.verify_action(action, attempt_id, target, camera, frames). The robot knowledge document describes the chronological checkpoints for press, key and kong. The returned receipt is also included in cell feedback and appended to action_verifications.jsonl in the episode's cell workspace. Button counts are per target and episode.

With no matching calibration the policy requests an independent image-only review from the existing configured model. Each review receives three named, native-resolution RGB frames and the target label. The response contains separate visual criteria. Missing observations and ambiguous visual evidence produce unknown. One review can make at most one additional model request per Python cell. Its request, response and usage are included in the episode audit and usage totals. Checkpoints are chosen by the acting agent. Model estimates require validation against independently labeled videos.

Operators can optionally set ROBODOJO_ACTION_CALIBRATION to a trusted JSON file indexed by action, target label and camera name. A press entry supplies cap_roi, base_roi, direction, min_travel_px and optional return_tolerance_px in native image coordinates. The key and kong schemas are documented in src/robodojo/hosts/object_verification.py. Their reference patches can be JSON RGB byte arrays. Calibrate on independently labeled data with matching viewpoint, object features, optics, resolution and scale. The package ships without scene-specific calibration.

The strategy has a private runtime and uses ports 50370 through 50399 for up to 30 configured instances. The environment supplies the official task verdict.
