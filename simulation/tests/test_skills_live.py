"""Opt-in real physics/rendering test: KNOCK2SEE_LIVE_TEST=1 python -m unittest discover -s tests."""
import os
import time
import unittest

from knock2see_sim.server import Simulation


@unittest.skipUnless(os.environ.get("KNOCK2SEE_LIVE_TEST") == "1", "requires MuJoCo and EGL")
class LiveSkillsTest(unittest.TestCase):
    def test_skills_and_cancellation(self):
        os.environ.setdefault("MUJOCO_GL", "egl")
        sim = Simulation(size=128, fps=10, object_xml=os.environ.get("KNOCK2SEE_TEST_OBJECT"))
        sim.thread.start()

        def wait_for(predicate, timeout=90):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                with sim.lock:
                    state = dict(sim.state)
                self.assertNotEqual(state.get("status"), "error", state)
                if predicate(state):
                    return state
                time.sleep(0.05)
            self.fail(f"Timed out: {state}")

        def run(name):
            with sim.lock:
                old_frame = sim.state["frame_id"]
            sim.command({"command": "skill", "name": name})
            state = wait_for(lambda s: s.get("frame_id", 0) > old_frame and
                             s.get("skill_result", {}).get("name") == name
                             if s.get("skill_result") else False)
            self.assertTrue(state["skill_result"]["success"], state["skill_result"])
            return state

        def reset():
            old_frame = sim.state["frame_id"]
            sim.command({"command": "reset"})
            wait_for(lambda s: not sim.reset_requested and s["frame_id"] > old_frame and
                     s.get("gripper") == "open" and s["sim_time"] < 1)

        try:
            wait_for(lambda s: s.get("status") == "running")
            run("pick")
            state = run("knock")
            self.assertTrue(state["skill_result"]["info"]["already_held"])
            self.assertIn("impact_sim_time_s", state["skill_result"]["info"])
            for material in ("ceramic", "glass", "metal", "plastic"):
                state = run(f"sort_{material}")
                self.assertEqual(state["skill_result"]["info"]["landed_bin"], material)
                reset()
            for command in ("stop", "pause", "reset"):
                sim.command({"command": "skill", "name": "knock"})
                state = wait_for(lambda s: s.get("skill") == "knock" and s["skill_steps"] > 2)
                self.assertTrue(sim.frame)
                sim.command({"command": "camera", "camera": "agentview"})
                sim.command({"command": command})
                state = wait_for(lambda s: s.get("skill_result") and
                                 s["skill_result"]["message"] == f"Cancelled by {command}")
                self.assertFalse(state["skill_result"]["success"])
                if command == "pause":
                    before = state["sim_time"]
                    time.sleep(0.25)
                    self.assertEqual(sim.state["sim_time"], before)
                    sim.command({"command": "resume"})
                reset()
        finally:
            sim.shutdown.set()
            sim.thread.join(timeout=10)
            self.assertFalse(sim.thread.is_alive())
