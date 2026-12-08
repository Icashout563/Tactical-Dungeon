"""A compact 129-state dungeon MDP (128 bucket combinations plus terminal)."""
from itertools import product
import random
import json

# State = (floor, health, stamina, potions, relics, threat, mana).
# floor is 1 or 2. All other fields are binary buckets (0=low/empty, 1=high/full).
TERMINAL = ('end',)
STATES = list(product((1,2), (0,1), (0,1), (0,1), (0,1), (0,1), (0,1))) + [TERMINAL]
START = (1,1,1,1,0,1,1)
ACTIONS = ('advance','rest','drink_potion','retreat','scan')


def actions(state):
    if state == TERMINAL:
        return []
    result = ['advance','rest','retreat']
    if state[3] and not state[1]:
        result.append('drink_potion')
    if state[6] and state[5]:
        result.append('scan')
    return result


class DungeonMDP:
    def __init__(self, danger=0.35, seed=1, scan_cost=2):
        self.danger = danger
        self.rng = random.Random(seed)
        self.scan_cost = scan_cost
        self.state = START

    def transitions(self, state, action):
        # A list of (probability, next state, reward).
        f,h,s,p,r,t,m = state
        if action == 'retreat':
            return [(1,TERMINAL, 8*r-2)]
        if action == 'rest':
            return [(1,(f,h,1,p,r,t,m),-1)]
        if action == 'drink_potion':
            return [(1,(f,1,s,0,r,t,m),-2)]
        if action == 'scan':
            # Mana is spent and advance becomes safer through precautions.
            return [(1,(f,h,s,p,r,0,0),-self.scan_cost)]
        risk = min(.95, self.danger * (1 if t else .35) + (.15 if not s else 0) + .05)
        if f == 1:
            safe = (2,h,0,p,1,1,m)
            injured = (2,0,0,p,1,1,m) if h else TERMINAL
            reward = 5
        else:
            safe = TERMINAL
            injured = TERMINAL
            reward = 15 + 8*r
        bad_reward = reward-9 if h else -30
        return [(1-risk,safe,reward),(risk,injured,bad_reward)]

    def reset(self, state=START):
        self.state = state
        return self.state

    def step(self, action):
        if action not in actions(self.state):
            raise ValueError('Invalid action')
        roll = self.rng.random()
        cumulative = 0
        outcomes = self.transitions(self.state,action)
        for probability, nxt, reward in outcomes:
            cumulative += probability
            if roll <= cumulative:
                break
        self.state = nxt
        return nxt, reward, nxt == TERMINAL


def q_value(model, state, action, values, gamma):
    return sum(p*(r+gamma*values[nxt]) for p,nxt,r in model.transitions(state,action))


def greedy(model,state,values,gamma):
    return max(actions(state),key=lambda a: q_value(model,state,a,values,gamma))


def value_iteration(model, gamma=.9, threshold=1e-9, log=False):
    values = dict.fromkeys(STATES,0.0)
    history = []
    events = []
    while True:
        new = {s: max(q_value(model,s,a,values,gamma) for a in actions(s)) if actions(s) else 0.0 for s in STATES}
        change = max(abs(new[s]-values[s]) for s in STATES)
        values = new
        history.append(change)
        if log:
            events.append({'values':dict(values),'policy':{s:greedy(model,s,values,gamma) for s in STATES if actions(s)}})
        if change < threshold:
            break
    policy = {s:greedy(model,s,values,gamma) for s in STATES if actions(s)}
    return values,policy,history,events


def evaluate_policy(model,policy,gamma=.9,threshold=1e-9):
    values = dict.fromkeys(STATES,0.0)
    while True:
        new = {s:q_value(model,s,policy[s],values,gamma) if s in policy else 0.0 for s in STATES}
        change = max(abs(new[s]-values[s]) for s in STATES)
        values = new
        if change < threshold:
            return values


def policy_iteration(model,gamma=.9):
    policy = {s:'retreat' for s in STATES if actions(s)}
    history = []
    while True:
        values = evaluate_policy(model,policy,gamma)
        new = {s:greedy(model,s,values,gamma) for s in policy}
        history.append(sum(new[s]!=policy[s] for s in policy))
        if new == policy:
            return values,policy,history
        policy = new


def export_model(model, filename, gamma=.9):
    # Neutral JSON format. Convert to instructor's MDP Explorer format if required.
    rows = []
    for state in STATES:
        for action in actions(state):
            for probability,nxt,reward in model.transitions(state,action):
                rows.append({'state':str(state),'action':action,'next_state':str(nxt),'probability':probability,'reward':reward})
    with open(filename,'w') as file:
        json.dump({'gamma':gamma,'states':[str(s) for s in STATES],'terminal':str(TERMINAL),'transitions':rows},file,indent=2)
