"""Command ownership checks; run with python -m unittest discover -s tests."""
import unittest

from knock2see_sim.server import Simulation, validate_command


class CommandTests(unittest.TestCase):
    def setUp(self):
        self.sim = Simulation()
        self.sim.state = {"status": "running"}

    def test_cup_selection_owns_loading_and_rejects_unknown_paths(self):
        self.sim.cup_catalog = [{"id": "glass", "label": "Glass", "path": "glass/cup.xml"}]
        with self.assertRaises(ValueError):
            self.sim.command({"command": "select_cup", "cup_id": "../../cup.xml"})
        self.sim.command({"command": "select_cup", "cup_id": "glass"})
        self.assertEqual(self.sim.state["status"], "loading")
        self.assertEqual(self.sim.pending_cup["path"], "glass/cup.xml")
        for command in ({"command": "skill", "name": "pick"}, {"command": "reset"},
                        {"command": "select_cup", "cup_id": "glass"}):
            with self.assertRaises(ValueError):
                self.sim.command(command)

    def test_cannot_change_cups_during_skill(self):
        self.sim.cup_catalog = [{"id": "glass", "label": "Glass", "path": "glass/cup.xml"}]
        self.sim.command({"command": "skill", "name": "pick"})
        with self.assertRaises(ValueError):
            self.sim.command({"command": "select_cup", "cup_id": "glass"})
        self.assertIsNone(self.sim.pending_cup)

    def test_all_skills_and_invalid_names(self):
        for name in ("pick", "knock", "sort_ceramic", "sort_glass", "sort_metal", "sort_plastic"):
            validate_command({"command": "skill", "name": name})
        for name in (None, "sort", "move", [], {}):
            with self.assertRaises(ValueError):
                validate_command({"command": "skill", "name": name})

    def test_skill_owns_arm_immediately(self):
        self.sim.command({"command": "move", "action": [0.1] * 6})
        self.sim.command({"command": "skill", "name": "knock"})
        self.assertEqual(self.sim.action, [0] * 6)
        self.assertEqual(self.sim.deadline, 0)
        for command in ({"command": "skill", "name": "pick"},
                        {"command": "move", "action": [0.1] * 6},
                        {"command": "gripper", "value": -1}):
            with self.assertRaises(ValueError):
                self.sim.command(command)
        self.sim.command({"command": "camera", "camera": "agentview"})
        self.assertEqual(self.sim.camera, "agentview")

    def test_cancellation_and_pause(self):
        for command in ("stop", "pause", "reset"):
            with self.subTest(command=command):
                self.setUp()
                self.sim.command({"command": "skill", "name": "knock"})
                self.sim.command({"command": command})
                self.assertEqual(self.sim.cancel_reason, f"Cancelled by {command}")
                # Ownership remains until the simulation thread acknowledges cancellation.
                with self.assertRaises(ValueError):
                    self.sim.command({"command": "skill", "name": "pick"})
        self.assertTrue(self.sim.reset_requested)

    def test_cannot_start_while_paused_starting_or_reset_pending(self):
        for status, paused, reset in (("starting", False, False), ("error", False, False),
                                      ("running", True, False), ("running", False, True)):
            self.sim.state["status"] = status
            self.sim.paused = paused
            self.sim.reset_requested = reset
            with self.assertRaises(ValueError):
                self.sim.command({"command": "skill", "name": "pick"})


if __name__ == "__main__":
    unittest.main()
