import unittest
from dungeon import Dungeon
import search, csp, game_trees, mdp, q_learning, bayes_net

class TestComponents(unittest.TestCase):
    def test_search(self):
        for difficulty in ('easy','medium','hard'):
            for seed in range(1,21):
                d=Dungeon(seed,difficulty)
                goal=d.relics[1]
                baseline=search.solve(d,d.start,goal)['cost']
                self.assertTrue(search.consistent(d,goal))
                for method in ('manhattan','terrain'):
                    self.assertEqual(baseline,search.solve(d,d.start,goal,method)['cost'])

    def test_csp(self):
        for method in ('plain','mrv','forward','ac3'):
            result=csp.solve(method)
            self.assertEqual(set(result['assignment']),set(csp.domains_for()))
            self.assertTrue(csp.valid(result['assignment']))
            self.assertIsNone(csp.solve(method,relic_weight=4)['assignment'])

    def test_game(self):
        for hp in range(2,11,2):
            state=(hp,7,0)
            plain=game_trees.minimax(state,pruning=False)
            for ordered in (True,False):
                self.assertEqual(plain['value'],game_trees.minimax(state,ordered=ordered)['value'])
        _,a,b=game_trees.risk_example()
        self.assertNotEqual(a['action'],b['action'])

    def test_mdp(self):
        model=mdp.DungeonMDP()
        self.assertLessEqual(len(mdp.STATES),150)
        for s in mdp.STATES:
            for a in mdp.actions(s):
                outcomes=model.transitions(s,a)
                self.assertAlmostEqual(sum(p for p,_,_ in outcomes),1)
                self.assertTrue(all(n in mdp.STATES for _,n,_ in outcomes))
        v,p,_,_=mdp.value_iteration(model)
        w,q,_=mdp.policy_iteration(model)
        self.assertEqual(p,q)
        self.assertLess(max(abs(v[s]-w[s]) for s in v),1e-6)

    def test_learning(self):
        model=mdp.DungeonMDP()
        r=q_learning.train(model,episodes=50)
        self.assertEqual(len(r['rewards']),50)
        self.assertTrue(all(a in mdp.actions(s) for s,a in r['policy'].items()))

    def test_bayes(self):
        for query,evidence in [('BossAmbush',{'Footsteps':True}),('CursedChest',{'RuneGlow':True}),('RoomType',{'TorchFlicker':True})]:
            self.assertAlmostEqual(bayes_net.variable_elimination(query,evidence)[True],bayes_net.enumeration(query,evidence)[True])
        self.assertGreaterEqual(bayes_net.scan_decision({'Footsteps':True})['vpi'],0)

if __name__=='__main__':
    unittest.main()
