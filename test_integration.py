import unittest
from agent import DungeonAgent


class TestIntegration(unittest.TestCase):

    def setUp(self):
        self.agent = DungeonAgent(
            seed=7,
            difficulty="medium"
        )

    def test_trap_damage(self):
        self.agent.rng.seed(1)
        self.agent.handle_trap()

        self.assertEqual(self.agent.health, 8)

    def test_trap_avoided(self):
        self.agent.rng.seed(2)
        self.agent.handle_trap()

        self.assertEqual(self.agent.health, 10)

    def test_trap_defeat(self):
        self.agent.health = 1
        self.agent.rng.seed(1)
        self.agent.handle_trap()

        self.assertEqual(self.agent.health, 0)
        self.assertTrue(self.agent.finished)
        self.assertFalse(self.agent.success)

    def test_guardian_removed(self):

        # Find the guardian's current location.
        guardians = self.agent.dungeon.guardian_positions(
            self.agent.turn
        )

        self.agent.position = guardians[0]
        self.agent.check_guardian()

        self.assertEqual(self.agent.guardians_defeated, 1)
        self.assertIn(0, self.agent.defeated_guardians)

        # Move forward one turn.
        self.agent.turn += 1

        guardians = self.agent.dungeon.guardian_positions(
            self.agent.turn
        )

        self.agent.position = guardians[0]
        self.agent.check_guardian()

        # The defeated guardian should not return.
        self.assertEqual(self.agent.guardians_defeated, 1)

        # Only the second-floor guardian remains.
        remaining = self.agent.active_guardians()

        self.assertEqual(len(remaining), 1)
        self.assertEqual(remaining[0][0], 1)

if __name__ == "__main__":
    unittest.main()