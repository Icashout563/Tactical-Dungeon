"""Reproducible experiments. Run python experiments.py to generate CSV results."""
import csv
import json
import statistics
from pathlib import Path
from dungeon import Dungeon
import search
import csp
import game_trees as games
import mdp
import q_learning
import bayes_net as bayes

OUTPUT = Path(__file__).parent / 'results'


def save_csv(name,rows):
    if not rows:
        return
    with open(OUTPUT/name,'w',newline='') as file:
        writer = csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    OUTPUT.mkdir(exist_ok=True)
    rows = []
    for difficulty in ('easy','medium','hard'):
        for seed in range(1,21):
            dungeon = Dungeon(seed,difficulty)
            # Each seed tests a route to a relic and a route back to the exit.
            for label,start,goal in [('relic',dungeon.start,dungeon.relics[1]),('exit',dungeon.relics[1],dungeon.exit)]:
                assert search.consistent(dungeon,goal)
                baseline = search.solve(dungeon,start,goal,blocked=dungeon.guardian_positions(0))
                for method in ('ucs','manhattan','terrain'):
                    result = baseline if method == 'ucs' else search.solve(dungeon,start,goal,method,dungeon.guardian_positions(0))
                    assert result['path'] and result['cost'] == baseline['cost']
                    rows.append(dict(difficulty=difficulty,seed=seed,route=label,method=method,**{k:result[k] for k in ('cost','expanded','generated','max_frontier','seconds')}))
    save_csv('search.csv',rows)
    rows = []
    for clusters in (1,2,3,4):
        for weight in (0,2,4):
            for method in ('plain','mrv','forward','ac3'):
                result = csp.solve(method,clusters,weight)
                if result['assignment'] is not None:
                    assert csp.valid(result['assignment'],weight)
                rows.append(dict(clusters=clusters,relic_weight=weight,method=method,solved=result['assignment'] is not None,**{k:result[k] for k in ('attempts','backtracks','seconds')}))
    save_csv('csp.csv',rows)
    rows = []
    for hp in (3,6,10):
        for enemy in (4,7,10):
            state = (hp,enemy,0)
            plain = games.minimax(state,pruning=False,ordered=False)
            for ordering in (False,True):
                result = games.minimax(state,ordered=ordering)
                assert result['value'] == plain['value']
                rows.append(dict(health=hp,guardian=enemy,ordered=ordering,plain_nodes=plain['visited'],pruned_nodes=result['visited'],pruning_rate=1-result['visited']/plain['visited']))
    save_csv('games.csv',rows)
    state,neutral,cautious = games.risk_example()
    save_csv('risk_example.csv',[dict(state=state,neutral_action=neutral['action'],cautious_action=cautious['action'],neutral_value=neutral['value'],cautious_value=cautious['value'])])
    model = mdp.DungeonMDP()
    v,policy,vi,_ = mdp.value_iteration(model)
    pv,pp,pi = mdp.policy_iteration(model)
    assert policy == pp and max(abs(v[s]-pv[s]) for s in v)<1e-6
    mdp.export_model(model,OUTPUT/'mdp_model.json')
    save_csv('value_iteration.csv',[dict(sweep=i+1,max_change=x) for i,x in enumerate(vi)])
    save_csv('policy_iteration.csv',[dict(iteration=i+1,changed_actions=x) for i,x in enumerate(pi)])
    save_csv('policy.csv',[dict(state=s,value=v[s],action=policy[s]) for s in policy])
    rows=[]
    for gamma in (.5,.9,.99):
        for danger in (.15,.35,.65):
            _,p,_,_=mdp.value_iteration(mdp.DungeonMDP(danger),gamma)
            rows.append(dict(gamma=gamma,danger=danger,start_action=p[mdp.START],retreat_states=list(p.values()).count('retreat'),changed=sum(p[s]!=policy[s] for s in p)))
    save_csv('sensitivity.csv',rows)
    curves=[]; summaries=[]
    for strategy in ('decay','optimistic'):
        runs=[]
        for seed in range(1,6):
            result=q_learning.train(mdp.DungeonMDP(seed=seed),seed,strategy)
            runs.append(result['rewards'])
            learned=result['policy']
            learned_values=mdp.evaluate_policy(model,learned)
            summaries.append(dict(strategy=strategy,seed=seed,agreement=sum(learned[s]==policy[s] for s in policy)/len(policy),start_value_gap=v[mdp.START]-learned_values[mdp.START],mean_value_gap=statistics.mean(v[s]-learned_values[s] for s in policy)))
        # Average 100 training episodes per point; variability across five seeds.
        for i in range(0,len(runs[0]),100):
            window=[statistics.mean(r[i:i+100]) for r in runs]
            curves.append(dict(strategy=strategy,episode=i+100,mean=statistics.mean(window),low=min(window),high=max(window),offline_optimum=statistics.mean(v[s] for s in policy)))
    save_csv('rl_summary.csv',summaries)
    save_csv('rl_curves.csv',curves)
    rows=[]
    for query,evidence in [('BossAmbush',{'Footsteps':True}),('CursedChest',{'RuneGlow':True}),('RoomType',{'TorchFlicker':True,'Footsteps':False})]:
        ve=bayes.variable_elimination(query,evidence)[True]
        enum=bayes.enumeration(query,evidence)[True]
        assert abs(ve-enum)<1e-10
        rows.append(dict(query=query,evidence=evidence,variable_elimination=ve,enumeration=enum))
    save_csv('bayes.csv',rows)
    save_csv('vpi.csv',[bayes.scan_decision({'Footsteps':True},cost/2) for cost in range(25)])
    print('Experiments complete. CSV and model files are in',OUTPUT)

if __name__=='__main__':
    run()
