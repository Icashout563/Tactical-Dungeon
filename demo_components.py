"""Quick standalone smoke demo. This is NOT the integrated episode loop."""
import argparse
from dungeon import Dungeon
import search, csp, game_trees, mdp, q_learning, bayes_net


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--difficulty', choices=['easy','medium','hard'], default='easy')
    args = parser.parse_args()
    d = Dungeon(args.seed,args.difficulty)
    d.display()
    for method in ('ucs','manhattan','terrain'):
        result = search.solve(d,d.start,d.relics[1],method,d.guardian_positions(0))
        print(method, 'cost:',result['cost'],'expanded:',result['expanded'])
    print('Loadout:',csp.solve()['assignment'])
    state,neutral,cautious = game_trees.risk_example()
    print('Combat:',state,'neutral:',neutral['action'],'cautious:',cautious['action'])
    model = mdp.DungeonMDP(seed=args.seed)
    values,policy,history,_ = mdp.value_iteration(model)
    print('MDP states:',len(mdp.STATES),'VI sweeps:',len(history),'start action:',policy[mdp.START])
    result = q_learning.train(model,args.seed,episodes=1000)
    print('Learned start action:',result['policy'][mdp.START])
    print('Scan decision:',bayes_net.scan_decision({'Footsteps':True}))

if __name__ == '__main__':
    main()
