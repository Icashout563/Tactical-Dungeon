
from dungeon import Dungeon, COST
import search
import csp
import bayes_net
import game_trees
import random
import mdp
import q_learning

class DungeonAgent:

    def __init__(self, seed=7, difficulty="medium",
                 method="terrain", strategy="mdp"):

        self.dungeon = Dungeon(seed, difficulty)
        self.seed = seed
        self.difficulty = difficulty
        self.method = method

        self.position = self.dungeon.start
        self.relics_collected = []
        self.turn = 0
        self.total_cost = 0
        self.mana = 10
        self.health = 10
        self.stamina = 10
        self.potions = 1
        self.mdp_model = mdp.DungeonMDP(
            danger=0.35,
            seed=seed
        )

        (
            self.mdp_values,
            self.mdp_policy,
            self.mdp_history,
            _
        ) = mdp.value_iteration(self.mdp_model)

        self.mdp_decisions = []
        self.strategy = strategy

        print("Training Q-Learning agent...")

        self.rl_result = q_learning.train(
            mdp.DungeonMDP(danger=0.35, seed=seed),
            seed=seed,
            strategy="decay",
            episodes=12000
        )

        self.rl_policy = self.rl_result["policy"]
        self.rl_rewards = self.rl_result["rewards"]
        self.rl_decisions = []

        print("Q-Learning training complete.")
        self.combat_count = 0
        self.guardians_defeated = 0
        self.defeated_guardians = set()
        self.rng = random.Random(seed)
        self.threat_probability = 0.0
        self.finished = False
        self.success = False

        self.history = []
        self.path = []
        self.events = []

        # Assign equipment using CSP
        result = csp.solve(method="ac3")
        self.loadout = result["assignment"]

        if self.loadout is None:
            raise RuntimeError("No valid loadout found.")

        self.record("Party equipment assigned.")

    def record(self, message):
        self.events.append(message)
        print(message)

    def get_goal(self):

        # Collect each relic before escaping
        for relic in self.dungeon.relics:
            if relic not in self.relics_collected:
                return relic

        return self.dungeon.exit
    def active_guardians(self):
        guardians = self.dungeon.guardian_positions(self.turn)

        return [g for g in guardians
                if g[0] not in self.defeated_guardians]
    

    
    def plan_route(self):

        goal = self.get_goal()

        guardians = self.active_guardians()

        result = search.solve(
            self.dungeon,
            self.position,
            goal,
            method=self.method,
            blocked=guardians,
            log=True
        )

        self.path = result["path"]

        return result

    def assess_threat(self):

        guardians = self.active_guardians()

        f, r, c = self.position

        nearby = any(
            gf == f and abs(gr - r) + abs(gc - c) <= 3
            for gf, gr, gc in guardians
        )

        evidence = {
            "Footsteps": nearby,
            "RuneGlow": self.dungeon.tile(
                self.position
            ) == "T"
        }

        result = bayes_net.scan_decision(
            evidence,
            mana_cost=2
        )

        self.threat_probability = result["posterior"]

        self.record(
            f"Ambush probability: "
            f"{self.threat_probability:.2%}"
        )

        if result["decision"] == "scan" and self.mana >= 2:
            self.mana -= 2
            self.record(
                f"Scan recommended and mana spent. "
                f"Remaining mana: {self.mana}"
            )


    def fight_guardian(self):

        self.combat_count += 1
        state = (self.health, 6, 0)

        self.record("\nGUARDIAN ENCOUNTER")

        for round_number in range(1, 21):

            if game_trees.terminal(state):
                break

            result = game_trees.minimax(
                state,
                depth=4,
                pruning=True,
                ordered=True
            )

            prediction = game_trees.expectimax(
                state,
                depth=4,
                risk_averse=True
            )

            action = result["action"]

            if self.health <= 4:
                action = prediction["action"]

            self.record(
                f"Combat round {round_number}: "
                f"{action}"
            )

            state = game_trees.party_move(
                state, action
            )

            if not game_trees.terminal(state):

                enemy_action = self.rng.choice(
                    game_trees.GUARDIAN_ACTIONS
                )

                state = game_trees.guardian_move(
                    state, enemy_action
                )

            self.health = state[0]

            self.record(
                f"Party health: {state[0]} | "
                f"Guardian health: {state[1]}"
            )

        if state[1] <= 0 and state[0] > 0:

            self.guardians_defeated += 1
            self.record("Guardian defeated!")
            return True

        self.finished = True
        self.success = False

        self.record("Combat failed.")
        return False


    def check_guardian(self):
        f, r, c = self.position

        for gf, gr, gc in self.active_guardians():
            distance = abs(gr - r) + abs(gc - c)

            if gf == f and distance <= 1:

                if self.fight_guardian():
                    self.defeated_guardians.add(gf)

                return

    def strategic_decision(self):

        floor = self.position[0] + 1

        state = (
            floor,
            int(self.health > 4),
            int(self.stamina > 4),
            int(self.potions > 0),
            int(len(self.relics_collected) > 0),
            int(self.threat_probability > 0.5),
            int(self.mana >= 2)
        )

        mdp_action = self.mdp_policy[state]
        rl_action = self.rl_policy[state]

        self.mdp_decisions.append(mdp_action)
        self.rl_decisions.append(rl_action)

        self.record(f"MDP recommendation: {mdp_action}")
        self.record(f"Q-Learning recommendation: {rl_action}")

        if self.strategy == "q_learning":
            action = rl_action
        else:
            action = mdp_action

        self.record(f"Selected action: {action}")

        if action == "rest":
            self.stamina = 10
            self.record("Party restored stamina.")
            self.turn += 1
            return False

        elif action == "drink_potion":
            if self.potions > 0:
                self.potions -= 1
                self.health = 10
                self.record("Potion restored health.")
                self.turn += 1
                return False

        elif action == "scan":
            if self.mana >= 2:
                self.mana -= 2
                self.record("Strategic scan performed.")

        elif action == "retreat":
            self.record(
                "MDP recommends retreating."
            )

        return True

    def handle_trap(self):
        self.record("Trap encountered.")

        # A trap has a chance of causing damage.
        if self.rng.random() < self.mdp_model.danger:
            self.health = max(0, self.health - 2)
            self.record(f"Trap caused 2 damage. Health: {self.health}")
        else:
                self.record("Party avoided trap damage.")

        if self.health == 0:
            self.finished = True
            self.success = False
            self.record("MISSION FAILED: Party defeated by a trap.")

    def step(self):

        if self.finished:
            return

        self.assess_threat()
        self.check_guardian()

        if self.finished:
            return
        if not self.strategic_decision():
            return
        result = self.plan_route()

        if not result["path"]:
            self.record("No available route.")
            self.finished = True
            return

        if len(self.path) > 1:

            self.position = self.path[1]
            self.turn += 1

            tile = self.dungeon.tile(self.position)
            cost = COST[tile]

            self.total_cost += cost
            self.stamina = max(0, self.stamina - cost)
            self.history.append(self.position)

            self.record(
                f"Turn {self.turn}: "
                f"Position {self.position} | "
                f"Tile {tile} | Cost {cost}"
            )

            if tile == "T":
                self.handle_trap()
                if self.finished:
                    return

            elif tile == "M":
                self.record("Mud slowed the party.")

            elif tile == "S":
                self.record("Staircase reached.")

        if (
            self.position in self.dungeon.relics
            and self.position not in self.relics_collected
        ):

            self.relics_collected.append(self.position)

            self.record(
                f"Relic collected! "
                f"{len(self.relics_collected)}/"
                f"{len(self.dungeon.relics)}"
            )

        if (
            len(self.relics_collected)
            == len(self.dungeon.relics)
            and self.position == self.dungeon.exit
        ):

            self.finished = True
            self.success = True

            self.record("MISSION SUCCESSFUL!")

    def run(self, max_turns=500):

        print("\nTACTICAL DUNGEON AI")
        print("Difficulty:", self.difficulty)
        print("Seed:", self.seed)
        print("Search method:", self.method)
        print("Loadout:", self.loadout)
        print("-" * 50)

        while not self.finished and self.turn < max_turns:
            self.step()

        if not self.finished:
            self.finished = True
            self.record("Maximum turns reached.")

        self.summary()

    def summary(self):

        print("\nMISSION SUMMARY")
        print("-" * 50)
        print("Success:", self.success)
        print("Turns:", self.turn)
        print("Total movement cost:", self.total_cost)
        print("Relics collected:", len(self.relics_collected))
        print("Final position:", self.position)
        print("Remaining health:", self.health)
        print("Combat encounters:", self.combat_count)
        print("Guardians defeated:", self.guardians_defeated)
        print("Remaining mana:", self.mana)
        print("Remaining stamina:", self.stamina)
        print("Remaining potions:", self.potions)
        print("MDP decisions:", len(self.mdp_decisions))
        print("MDP convergence sweeps:", len(self.mdp_history))
        matches = sum(
            self.rl_policy[s] == self.mdp_policy[s]
            for s in self.mdp_policy
        )

        agreement = matches / len(self.mdp_policy) * 100

        print("Active strategy:", self.strategy)
        print("RL training episodes:", len(self.rl_rewards))
        print("Policy agreement:", round(agreement, 2), "%")

        print(
            "Initial average reward:",
            round(sum(self.rl_rewards[:1000]) / 1000, 2)
        )

        print(
            "Final average reward:",
            round(sum(self.rl_rewards[-1000:]) / 1000, 2)
        )

if __name__ == "__main__":

    agent = DungeonAgent(
        seed=7,
        difficulty="medium",
        method="terrain",
        strategy="q_learning"
    )

    agent.run()
