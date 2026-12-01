from src.eval_client.batch_physics import advance_stations


class RecordingPhysicsInterface:
    def __init__(self):
        self.calls = []

    def simulate_scene(self, scene, dt, current_time):
        self.calls.append(("simulate", scene, dt, current_time))

    def fetch_results_scene(self, scene):
        self.calls.append(("fetch", scene))


def test_advance_stations_only_steps_scheduled_slots():
    interface = RecordingPhysicsInterface()
    scenes = [10, 20, 30]
    clocks = [4, 8, 12]

    advance_stations(interface, scenes, clocks, [0, 2], 0.02)

    assert interface.calls == [
        ("simulate", 10, 0.02, 0.08),
        ("fetch", 10),
        ("simulate", 30, 0.02, 0.24),
        ("fetch", 30),
    ]
    assert clocks == [5, 8, 13]
