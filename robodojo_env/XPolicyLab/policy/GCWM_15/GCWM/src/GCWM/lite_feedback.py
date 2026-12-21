"""Advisory display for the next Lite decision. No state reads or motion gates."""

from __future__ import annotations

from .lite_history import history_excerpt as history_excerpt


def endpoint_observations(record):
    """Show current object evidence separately from the low-level motion result."""
    summary = record.summary
    step = summary.get("step")
    if step is None or not record.env_steps:
        return {}
    if record.tool == "insert":
        obs = summary.get("insert_observation")
        if obs and obs.get("step") == step and obs.get("status") == "possible_lag":
            return {"insert_observation": obs}
        return {}
    changes = {
        side: obs for side, obs in (summary.get("release_change") or {}).items()
        if obs.get("step") == step
    }
    for side, obs in (summary.get("release_observation") or {}).items():
        if side in changes or obs.get("status") != "contradicted" or obs.get("step", step) != step:
            continue
        # A change of appearance alone does not establish loss of support.
        fields = {k: obs[k] for k in ("entity", "camera", "from_step", "shift_mm", "yaw_deg")
                  if k in obs}
        if obs.get("reason") or {"shift_mm", "yaw_deg"}.intersection(fields):
            changes[side] = dict(fields, step=step, next=obs.get("reason") or
                                 "Compare the visible footprint against the intended placement.")
    return {"release_change": changes} if changes else {}


def post_close_status(arm, step, phase, follow=None):
    """After a close, ready still means pre-close readiness, never carry permission."""
    signal = (follow or {}).get("status", "not_checked")
    hint = {
        "lost": "Recover the empty hand and prepare a fresh approach.",
        "needs_review": "Inspect contact and both ends before carrying. Check support if unstable.",
        "releasing": "Check support and separation. For a new grasp supply fresh geometry.",
        "unconfirmed": "Inspect both pads to distinguish a miss from a thin grasp.",
        "closure_stop": "Jaw stopped. If pads engage, try a short lift and compare both ends.",
        "load_declared": "Payload geometry is an estimate. Check that the object follows the hand.",
    }[phase]
    if phase in ("closure_stop", "load_declared"):
        if signal == "possible_lag":
            hint = "Compare both ends before lifting further. Check clearance to restore support."
        elif signal == "motion_consistent":
            hint = "Image motion fits the lift. Check orientation and contact separately."
        elif signal == "insufficient_evidence":
            hint = "Tracking inconclusive. Use available views to judge both ends."
    return dict(
        status="post_close", arm=arm, step=step, phase=phase, ready=False, ready_scope="close_only",
        follow_status=signal,
        review_first=phase in ("needs_review", "unconfirmed", "lost", "releasing") or (
            phase in ("closure_stop", "load_declared") and signal == "possible_lag"
        ),
        next=hint,
    )


def earlier_review(reviews, step):
    """A read-only observation can predate another motion in this same cell."""
    if step is not None:
        earlier = {a: s for a, s in reviews.items() if s < step}
        if earlier:
            return dict(
                reviewed_at=earlier,
                frame_step=step,
                next="Motion followed the grip concern in this cell. Compare current images "
                     "before carrying further. Printing a check cannot change that motion.",
            )


def transfer_note(stage, receiver, step, *, contact_required, inconclusive=False):
    """Describe a completed stage only, using the current release policy."""
    giver = "right" if receiver == "left" else "left"
    if stage == "close":
        checks = ["Verify receiver support for release evidence."]
        if inconclusive:
            checks.append("Only after visual confirmation set confirmed=True.")
        if contact_required:
            checks.append(
                "Before release check giver contact with "
                f"robo.contact_check('{giver}','release',step={step},camera='cam_{giver}_wrist',"
                "edges=marks) or cam_head showing giver TCP. With receiver support verified, "
                "use the check result c to branch: if c['status']=='ready': robo.transfer(...)."
            )
        checks.append(
            f"For intended receiver contact use arm='{receiver}', "
            f"body='gripper', obstacle='{giver}_payload', start=0."
        )
        return dict(
            stage="receiver_closed",
            giver=giver,
            receiver=receiver,
            frame_step=step,
            support="unverified",
            next=" ".join(checks),
        )
    if stage == "release":
        return dict(
            stage="giver_opened",
            giver=giver,
            receiver=receiver,
            frame_step=step,
            next="Check giver disengagement, receiver retention and retreat clearance "
            "before withdrawing.",
        )


def action_note(result, last, *, precision_arms=(), handoff_contact=None, handoff_release=None):
    """Report observed object risk independently of arm pose. Do not grant permissions."""
    motion = result.get("motion") or {}
    frame = motion.get("step")
    pause = result.get("motion_pause") or {}
    if (
        handoff_contact
        and pause.get("kind") == "contact_evidence_required"
        and (pause.get("arm"), pause.get("step")) == handoff_contact[:2]
    ):
        giver, step = handoff_contact[:2]
        peer = "left" if giver == "right" else "right"
        return dict(
            stage="handoff_release",
            giver=giver,
            receiver=peer,
            frame_step=step,
            next=f"Use a current view showing the {giver} giver TCP and contact "
            f"(cam_{giver}_wrist or cam_head). The {peer} receiver's support "
            "is separate release evidence. Once visually supported, "
            "retry on check status=='ready'. "
            f"For intended contact use {peer} gripper vs {giver}_payload from start=0.",
        )
    changed = last.summary.get("grasp_changes", {}) if last else {}
    # Earlier observations retain their source step in lift_observation.
    # A later move (including release) may have changed the grasp already.
    lag = [
        side
        for side, evidence in (result.get("lift_observation") or {}).items()
        if evidence.get("lift_step") == frame
    ]
    if lag or changed:
        from .transport_search import hold_advice

        issues = {side: "grip_changed" for side in changed or ()}
        for side in lag:
            issues[side] = "possible_pivot_or_drag"
        arms = motion.get("arms") or {}
        zero = [side for side in issues if arms.get(side, {}).get("gap_mm") == 0]
        for side in zero:
            issues[side] = "possible_loss"
        if zero:
            advice = ("Gap closed. Inspect current object location and pad contact before carrying "
                      "or opening. Distinguish a thin grasp from loss.")
        else:
            advice = (
                "Check both ends before any higher lift or carry. If unstable, check a return "
                "to known support. If using grasp_check after close, branch on review_first "
                "or phase, not ready. End the cell for new views if needed. " + hold_advice(issues)
            )
        return dict(
            object_state=issues,
            frame_step=frame,
            next=advice.strip(),
        )
    if not last or not motion.get("reached") or motion.get("blocked"):
        return None
    exchange = last.kwargs.get("handoff") or {}
    receiver = exchange.get("receiver")
    stage = exchange.get("stage")
    if stage in ("close", "release") and receiver in ("left", "right"):
        marker = handoff_contact if stage == "close" else handoff_release
        giver = "right" if receiver == "left" else "left"
        if marker and marker[:2] == (giver, frame):
            return transfer_note(
                stage,
                receiver,
                frame,
                contact_required=giver in precision_arms,
                inconclusive=stage == "close" and marker[3],
            )
    slide = motion.get("slide")
    if isinstance(slide, dict):
        from .slide_observation import slide_outcome

        if slide_outcome(slide.get("status")) == "contradicted":
            return dict(
                object_state=slide["status"],
                frame_step=frame,
                next=slide.get("next", "Check actual object travel."),
            )
    if motion.get("action") == "insert" and last.summary.get("seating_confirmed") is not True:
        status = "unverified" if last.summary.get("seating_confirmed") is None else "not_confirmed"
        note = dict(frame_step=frame, seating=status)
        if not result.get("insert_observation"):
            note["next"] = "Check part depth and support before release. Tip depth is inferred from the wrist."
        return note


def prioritize(payload, notice):
    """Stable order on the model wire only. Preserve the ledger and Python return."""
    motion = payload.get("motion")
    if motion and "step" in motion:
        fields = {
            "step": "frame_step",
            "estimated_depth": "estimated_depth_m",
            "lateral_error": "lateral_error_m",
        }
        payload["motion"] = {fields.get(k, k): v for k, v in motion.items()}
    if notice and not payload.keys() & {"motion_pause", "episode_finished", "exception", "error"}:
        # A printed candidate is often buried among unrelated previews.
        hint = notice[1]
        payload["handoff_hint"] = hint
        for key in ("stdout", "value"):
            if isinstance(payload.get(key), str):
                payload[key] = payload[key].replace(hint, "[see handoff_hint]")
    updates = (payload.get("scene_memory") or {}).get("updates") or []
    revisit = any(
        isinstance(u, dict) and ("return_when" in u or "revisit_once" in u) for u in updates
    )
    first = (
        "decision",
        "motion_pause",
        "exception",
        "error",
        "insert_observation",
        "release_change",
        "earlier_grip_review",
        "lift_observation",
        "lift_follow",
        "stationary_option",
        "placement_check",
        *(("scene_memory",) if revisit else ()),
        "transfer_check",
        "transport_comparison",
        "handoff_hint",
        "grasp_warnings",
        "contact_diagnostic",
        "fit_candidate",
        "withdrawal_recommendation",
        "motion",
        "preview_summary",
    )
    return {k: payload[k] for k in first if k in payload} | payload
