"""Six binary variables; True means the named condition is present."""
from itertools import product

NODES = ['RoomType','BossAmbush','CursedChest','Footsteps','RuneGlow','TorchFlicker']
PARENTS = {'RoomType':[], 'BossAmbush':['RoomType'], 'CursedChest':['RoomType'],
           'Footsteps':['BossAmbush'], 'RuneGlow':['CursedChest'],
           'TorchFlicker':['BossAmbush','CursedChest']}
# Each table gives P(node=True | parents), in parent order. False is 1-p.
CPT = {'RoomType':{():.35}, 'BossAmbush':{(False,):.12,(True,):.65},
       'CursedChest':{(False,):.10,(True,):.55}, 'Footsteps':{(False,):.15,(True,):.85},
       'RuneGlow':{(False,):.12,(True,):.80},
       'TorchFlicker':{(False,False):.08,(False,True):.55,(True,False):.65,(True,True):.90}}


def probability(node, assignment):
    p = CPT[node][tuple(assignment[parent] for parent in PARENTS[node])]
    return p if assignment[node] else 1-p


def assignments(names):
    for values in product((False,True),repeat=len(names)):
        yield dict(zip(names,values))


def factor(node, evidence):
    scope = PARENTS[node]+[node]
    free = [n for n in scope if n not in evidence]
    table = {}
    for row in assignments(free):
        full = dict(evidence,**row)
        table[tuple(row[n] for n in free)] = probability(node,full)
    return free, table


def multiply(first, second):
    a, at = first
    b, bt = second
    scope = a+[n for n in b if n not in a]
    table = {}
    for row in assignments(scope):
        table[tuple(row[n] for n in scope)] = at[tuple(row[n] for n in a)] * bt[tuple(row[n] for n in b)]
    return scope,table


def eliminate(f, node):
    scope,table = f
    remaining = [n for n in scope if n != node]
    new = {}
    for row in assignments(remaining):
        total = 0
        for v in (False,True):
            full = dict(row,**{node:v})
            total += table[tuple(full[n] for n in scope)]
        new[tuple(row[n] for n in remaining)] = total
    return remaining,new


def variable_elimination(query, evidence, log=None):
    if query in evidence:
        return {False:float(not evidence[query]),True:float(evidence[query])}
    factors = [factor(n,evidence) for n in NODES]
    for node in NODES:
        if node == query or node in evidence:
            continue
        selected = [f for f in factors if node in f[0]]
        factors = [f for f in factors if node not in f[0]]
        combined = selected[0]
        for f in selected[1:]:
            combined = multiply(combined,f)
        reduced = eliminate(combined,node)
        if log is not None:
            log.append({'eliminated':node,'input_scope':combined[0],'output_scope':reduced[0],'table':reduced[1]})
        factors.append(reduced)
    result = factors[0]
    for f in factors[1:]:
        result = multiply(result,f)
    table = result[1]
    total = sum(table.values())
    return {v:table[(v,)]/total for v in (False,True)}


def enumeration(query,evidence):
    totals = {False:0.0,True:0.0}
    for row in assignments(NODES):
        if any(row[n]!=v for n,v in evidence.items()):
            continue
        joint = 1
        for n in NODES:
            joint *= probability(n,row)
        totals[row[query]] += joint
    normalizer = sum(totals.values())
    return {v:p/normalizer for v,p in totals.items()}


def scan_decision(evidence, mana_cost=2):
    # The spell perfectly reveals BossAmbush. The chest is not revealed.
    # Open: gain 12 when safe, lose 20 when ambushed; avoid: utility 0.
    p = variable_elimination('BossAmbush',evidence)[True]
    open_now = 12*(1-p)-20*p
    act_value = max(0,open_now)
    observed_value = 12*(1-p)
    vpi = max(0,observed_value-act_value)
    return {'posterior':p,'open_now':open_now,'act_value':act_value,'observed_value':observed_value,
            'vpi':vpi,'cost':mana_cost,'net_value':observed_value-mana_cost,
            'decision':'scan' if vpi > mana_cost else ('open' if open_now>0 else 'avoid')}
