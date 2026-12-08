# Tactical Dungeon and Relic Extraction AI (Option 2)

This is a standalone draft of the five algorithmic components for the capstone. It uses Python standard library implementations, not prebuilt AI solvers. 
## Run in VS Code
Open this folder in VS Code. On a Mac, open Terminal > New Terminal and run:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m unittest -v
python experiments.py
python demo_components.py --seed 7 --difficulty medium
python -m pip install matplotlib
python plot_results.py
```

The algorithms and tests need no extra packages. Matplotlib is optional for figures. `experiments.py` regenerates CSV tables and an MDP JSON export. Runtimes will vary by computer. All random seed lists are explicit in the code.

## File guide and interfaces for integration

- `dungeon.py`: `Dungeon(seed,difficulty)` generates two 12x12 floors. Position = (floor index, row, column); indices start at zero. Terrain codes . corridor, M mud, T trap, # wall, S stairs, R relic, E exit. `guardian_positions(turn)` supplies a patrol snapshot; replan each turn. Trap risk is abstracted in the MDP; the controller must apply damage and movement rules. A relic is one extra weight unit per relic (pass the current weight into CSP); the map and the MDP do not track inventory together until the controller connects them.
- `search.py`: `solve(dungeon,start,goal,method,blocked,log=True)` returns path, cost, metrics, and per-expansion frontier/explored/path/g/h/f. Methods: ucs, manhattan, terrain. For Manhattan, cross-floor distance is distance to stairs + one stair move + distance to goal. It is the shortest distance in an obstacle-free unit-cost map. Terrain heuristic is exact distance on a relaxed map with trap cost reduced to 1 and guardians ignored. Both are consistent by the shortest-distance triangle inequality since real edge costs are at least relaxed costs, and relaxed distance dominates Manhattan. The terrain runtime includes precomputation. The frontier metric counts unique live nodes; generated counts successful insertions including the start; expanded counts nonstale pops including goal. Only a static patrol snapshot is guaranteed safe; replan on each turn.
- `csp.py`: `solve(method,clusters,relic_weight,log=True)` returns assignment, attempts, backtracks, seconds, and domain events. Each item has a carrier domain; optional armor and shield can be left out. Each trap cluster needs a Rogue role. Weight and slot limits are global, and shield and heavy armor are mutually exclusive. AC-3 tests binary support conditional on current assignments; global constraints are also checked for every partial assignment and on completion. Methods plain, mrv, forward (MRV+FC), ac3 (MRV+FC+AC-3). The fixed loadout is intentionally small and role domains are singleton; larger CSPs require richer item choices. Backtracks count failed recursive branches, not rejected assignments.
- `game_trees.py`: `minimax((health,guardian_health,loot),depth=4,pruning=True,ordered=True,log=True)` returns action/value and alpha-beta events. `expectimax(state,depth=2,risk_averse=False,log=True)` returns expected utility and chance-based choice. Health and loot help, enemy health hurts; defeat incurs a large penalty. Concave exponential utility punishes bad outcomes. `risk_example()` finds a real state where choices differ. Combat is an abstract party-level arena, not a per-character combat simulator.
- `mdp.py`: `DungeonMDP(danger=.35,seed=1,scan_cost=2)` has 129 states including terminal. State tuple = (floor 1/2, health bucket, stamina bucket, potions, relic bucket, threat, mana). The last six are binary. The map uses zero-based floors, so convert between representations. The state-space abstraction intentionally compresses carried relics and health; choose a consistent mapping in the controller. `actions(state)` lists available actions. `value_iteration(model, gamma, log=True)` returns values, policy, convergence changes and sweep events. `policy_iteration(model,gamma)` returns values, policy and changed-action counts. `export_model` writes a neutral JSON transition table; \ `scan` spends the mana token and reduces threat through precautions; the controller must coordinate this with the evidence and scan gate.
- `q_learning.py`: `train(environment,seed,strategy,episodes,gamma,alpha,log=True)` returns Q table, learned policy, rewards, sampled update events. Strategies decay and optimistic. The learner only uses environment reset/step and allowed actions, never transition probabilities. Exploring starts randomly sample abstract states. Returns are discounted; the CSV offline benchmark averages optimal values over the same uniform starting-state distribution. Low policy agreement is a possible outcome, not a fabricated convergence claim. For a live replay, select the learned policy action at the current state and call environment.step(action).
- `bayes_net.py`: six binary nodes and explicit conditional probability tables. `variable_elimination(query,evidence,log=[])` returns normalized probabilities, `enumeration` independently verifies them. `scan_decision(evidence,mana_cost)` computes VPI assuming a perfect revelation of BossAmbush, open versus avoid, and a cost in utility units. CursedChest influences evidence but is not directly revealed or penalized by the current decision utility. If scan is selected, the controller must reveal/sample the actual ambush condition, select open/avoid based on it and spend mana in the MDP state. The decision cost sweep is illustrative and must be aligned with the integrated reward scale.
- `experiments.py`: fixed seeds 1–20 per difficulty, two routes per map; tests heuristic consistency and search costs, CSP modes, pruning, risk utility flip, MDP convergence/sensitivity, two RL configurations with 5 seeds each, 3 Bayesian inference checks and VPI cost sweep.
- `test_components.py`: six unit test groups.
- `plot_results.py`: experimental plots from CSV files.
- `demo_components.py`: independent component smoke demo, not an integrated run.
