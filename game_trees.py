"""A small turn-based guardian encounter."""
import math

# State: (party health, guardian health, loot). Party health is 0..10.
ACTIONS = ('strike', 'guard', 'risky_strike')
GUARDIAN_ACTIONS = ('claw', 'heavy_claw')


def terminal(state):
    return state[0] <= 0 or state[1] <= 0


def utility(state, risk_averse=False):
    hp, enemy, loot = state
    score = hp * 2 - enemy * 2 + loot
    if hp <= 0:
        score -= 40
    elif enemy <= 0:
        score += 10
    if risk_averse:
        # Concave utility over the full range of possible scores.
        return -math.exp(-score / 12)
    return score


def party_move(state, action, damage=None, loot=0):
    hp, enemy, old_loot = state
    if action == 'guard':
        return min(10, hp+2), enemy, old_loot
    if damage is None:
        damage = 3 if action == 'strike' else 4
    return hp, max(0, enemy-damage), old_loot + loot


def guardian_move(state, action):
    hp, enemy, loot = state
    damage = 2 if action == 'claw' else 4
    return max(0,hp-damage), enemy, loot


def minimax(state, depth=4, pruning=True, ordered=True, log=False):
    stats = {'visited': 0, 'pruned': 0, 'events': []}
    def visit(s, remaining, maximizing, alpha, beta, path):
        stats['visited'] += 1
        if log:
            stats['events'].append({'kind':'visit','path':path,'state':s,'alpha':alpha,'beta':beta})
        if remaining == 0 or terminal(s):
            return utility(s), None
        actions = list(ACTIONS if maximizing else GUARDIAN_ACTIONS)
        transition = party_move if maximizing else guardian_move
        if ordered:
            actions.sort(key=lambda a: utility(transition(s,a)), reverse=maximizing)
        best = -float('inf') if maximizing else float('inf')
        chosen = None
        for i, action in enumerate(actions):
            value, _ = visit(transition(s,action), remaining-1, not maximizing, alpha, beta, path+(action,))
            if chosen is None or (maximizing and value > best) or (not maximizing and value < best):
                best, chosen = value, action
            if maximizing:
                alpha = max(alpha,best)
            else:
                beta = min(beta,best)
            if log:
                stats['events'].append({'kind':'bound','path':path,'alpha':alpha,'beta':beta,'value':best})
            if pruning and alpha >= beta:
                for skipped in actions[i+1:]:
                    stats['pruned'] += 1
                    if log:
                        stats['events'].append({'kind':'pruned','path':path+(skipped,)})
                break
        return best, chosen
    stats['value'], stats['action'] = visit(state, depth, True, -float('inf'), float('inf'), ())
    return stats


def chance_outcomes(state, action):
    # The risky attack has a chance of a valuable drop, but can fail entirely.
    if action == 'guard':
        return [(1.0, party_move(state, action))]
    if action == 'strike':
        rolls = [(0.8, 3, 2), (0.2, 2, 0)]
    else:
        rolls = [(0.55, 6, 12), (0.45, 0, 0)]
    return [(p, party_move(state, action, damage, loot)) for p,damage,loot in rolls]


def expectimax(state, depth=2, risk_averse=False, log=False):
    events = []
    def value(s, remaining, party_turn):
        if remaining == 0 or terminal(s):
            return utility(s, risk_averse), None
        if not party_turn:
            total = 0
            for probability, action in [(0.5,'claw'),(0.5,'heavy_claw')]:
                total += probability * value(guardian_move(s,action),remaining-1,True)[0]
            return total, None
        scores = {}
        for action in ACTIONS:
            scores[action] = sum(p * value(nxt,remaining-1,False)[0] for p,nxt in chance_outcomes(s,action))
        best = max(scores,key=scores.get)
        if log:
            events.append({'state':s,'depth':remaining,'scores':scores,'chosen':best})
        return scores[best], best
    score, action = value(state,depth,True)
    return {'value':score,'action':action,'events':events}


def risk_example():
    for health in range(1,11):
        for enemy in range(1,11):
            state = (health,enemy,0)
            neutral = expectimax(state)
            cautious = expectimax(state,risk_averse=True)
            if neutral['action'] != cautious['action']:
                return state, neutral, cautious
    raise AssertionError('No differing decision found')
