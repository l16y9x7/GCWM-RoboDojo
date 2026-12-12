from GCWM.preview_history import PreviewHistory


def waypoint(y, *, z=.94, pitch=0, arm="right"):
    return {arm: {"xyz": [0, y, z], "pitch": pitch, "path": "line"},
            "left" if arm == "right" else "right": {"hold": True}}


def blocked(segment=0):
    return {"feasible": False, "failed_segment": segment, "reason": "fixture blocks path",
            "collision": {"arm": "right", "body": "gripper", "obstacle": "fixture", "path_progress": .8}}


def add(history, result, route, cell=1, **changes):
    scope = dict(target="part", purpose="grasp", milestone_id=2, starts={"right": [0, 0, .94]})
    scope.update(changes)
    return history.record([result], [route], cell=cell, **scope)


def test_pass_and_block_are_distinct_and_only_one_cross_cell_reminder():
    history = PreviewHistory()
    assert not add(history, {"feasible": True}, [waypoint(.06)])
    assert not add(history, blocked(), [waypoint(.09, pitch=3)])
    assert not add(history, blocked(), [waypoint(.091, pitch=-1)])
    assert add(history, blocked(), [waypoint(.092, pitch=4)], cell=2)
    assert not add(history, blocked(), [waypoint(.093)], cell=3)
    row, = history.summary(target="part", purpose="grasp", milestone_id=2)
    assert (row["passed"], row["failed"], row["current_state"]) == (1, 4, True)
    assert row["approach"] == {"right": "line +y"}
    assert row["blockers"] == [dict(arm="right", body="gripper", obstacle="fixture", count=4)]
    assert row["passed_endpoint_bounds"]["right"]["xyz_m"] == [[0, .06, .94]] * 2
    assert row["blocked_command_bounds"]["right"]["xyz_m"] == [[0, .09, .94], [0, .093, .94]]
    # Path progress is not a TCP distance or a measured contact point.
    assert "path_progress" not in row


def test_distinct_scopes_revisions_and_reverse_approach_remain_independent():
    history = PreviewHistory()
    for change in ({}, {"target": "another part"}, {"purpose": "pull"}, {"milestone_id": 7}):
        assert not add(history, blocked(), [waypoint(.09)], **change)
    assert not add(history, blocked(), [waypoint(-.09)], cell=2)
    assert len(history.summary(target="part", purpose="grasp", milestone_id=2)) == 2
    history.geometry_changed()
    assert not add(history, blocked(), [waypoint(.091)], cell=3)
    assert [r["current_state"] for r in history.summary(limit=None)] == [True] + [False] * 5
    assert PreviewHistory().summary() == []


def test_partway_failure_reports_only_the_last_passing_and_blocked_segment():
    history = PreviewHistory()
    route = [waypoint(.04), waypoint(.07), waypoint(.12)]
    add(history, blocked(1), route)
    row, = history.summary()
    assert row["passed"] == 0
    assert row["passed_prefix_endpoint_bounds"]["right"]["xyz_m"] == [[0, .04, .94]] * 2
    assert row["blocked_command_bounds"]["right"]["xyz_m"] == [[0, .07, .94]] * 2
    assert "passed_endpoint_bounds" not in row


def test_predicted_miss_ends_history_at_the_failed_segment():
    history = PreviewHistory()
    route = [waypoint(.04), waypoint(.07), waypoint(-.12)]
    miss = dict(feasible=True, predicted_reached=False, failed_segment=1, reason="pitch error")
    assert not add(history, miss, route)
    row, = history.summary()
    assert (row["passed"], row["failed"]) == (0, 1)
    assert row["last_failed_segment"] == 1 and row["last_reason"] == "pitch error"
    assert row["approach"] == {"right": "line +y"}
    assert row["passed_prefix_endpoint_bounds"]["right"]["xyz_m"] == [[0, .04, .94]] * 2
    assert row["blocked_command_bounds"]["right"]["xyz_m"] == [[0, .07, .94]] * 2
    assert "passed_endpoint_bounds" not in row and "blockers" not in row


def test_native_skill_previews_and_unknown_verdicts():
    history = PreviewHistory()
    args = {"arm": "left", "entry_xyz": [0, .1, 1], "direction": [0, 0, -1], "depth": .01}
    add(history, {"feasible": True}, [args], skill="insert")
    add(history, {"feasible": True}, [{"arm": "both"}], skill="home")
    add(history, {"error": "timeout"}, [waypoint(.1)])
    home, insert = history.summary()
    assert home["approach"] == {"both": "home"}
    assert insert["approach"] == {"left": "-z"}
    assert insert["passed_endpoint_bounds"]["entry_xyz_m"] == [[0, .1, 1]] * 2
    assert insert["passed_endpoint_bounds"]["requested_depth_m"] == [.01, .01]


def test_recent_passes_do_not_hide_last_failure_from_a_short_review():
    history = PreviewHistory()
    add(history, blocked(), [waypoint(.09)])
    for cell in (2, 3, 4):
        history.geometry_changed()
        add(history, {"feasible": True}, [waypoint(.01)], cell=cell)
    latest, failure = history.summary(limit=2)
    assert latest["current_state"] and latest["last_cell"] == 4
    assert not failure["current_state"] and failure["failed"] == 1


def test_two_parallel_entries_and_a_small_adjustment():
    history = PreviewHistory()
    def parallel(x, cell):
        route = [waypoint(.09)]
        route[0]["right"]["xyz"][0] = x
        return add(history, blocked(), route, cell=cell, starts={"right": [x, 0, .94]})
    assert not parallel(-.09, 1)
    assert not parallel(.09, 2)
    assert parallel(.093, 3)
    assert [row["failed"] for row in history.summary()] == [2, 1]


def test_malformed_contact_and_unscoped_milestone():
    history = PreviewHistory()
    move = {**waypoint(.09), "contact": {"arm": "right", "body": [], "obstacle": {}, "start": {}}}
    assert not add(history, {"feasible": False, "reason": "invalid contact"}, [move], milestone_id=None)
    add(history, blocked(), [waypoint(.1)], milestone_id=2)
    assert len(history.summary(milestone_id=None)) == 1
    assert len(history.summary()) == 2
