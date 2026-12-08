"""Loadout CSP. Item variables choose carriers; role variables choose disarmers."""
from collections import deque
import time

PARTY = ['Warrior', 'Rogue', 'Mage']
CAPACITY = {'Warrior': 7, 'Rogue': 5, 'Mage': 4}
ITEMS = {'sword': (4, ['Warrior']), 'staff': (3, ['Mage']),
         'lockpick': (2, ['Rogue']), 'potion': (2, PARTY),
         'shield': (3, ['Warrior', 'Rogue']), 'heavy_armor': (4, ['Warrior'])}


def domains_for(clusters=2):
    # Try flexible items first in the plain baseline to expose backtracking.
    order = ['potion', 'shield', 'heavy_armor', 'sword', 'staff', 'lockpick']
    domains = {item: list(ITEMS[item][1]) for item in order}
    domains['shield'].append(None)
    domains['heavy_armor'].append(None)
    for i in range(clusters):
        domains['trap_role_' + str(i+1)] = ['Rogue']
    return domains


def valid(assignment, relic_weight=0):
    # A global constraint: total weight and number of items for each character.
    for person in PARTY:
        carried = [item for item in ITEMS if assignment.get(item) == person]
        weight = sum(ITEMS[item][0] for item in carried)
        if person == 'Warrior':
            weight += relic_weight
        if weight > CAPACITY[person] or len(carried) > 2:
            return False
    for item, (weight, allowed) in ITEMS.items():
        if item in assignment:
            carrier = assignment[item]
            if carrier not in allowed and not (carrier is None and item in ('shield','heavy_armor')):
                return False
    if assignment.get('shield') is not None and assignment.get('heavy_armor') is not None:
        return False
    for variable, person in assignment.items():
        if variable.startswith('trap_role_') and person != 'Rogue':
            return False
    return True


def solve(method='ac3', clusters=2, relic_weight=0, log=False):
    if method not in ('plain','mrv','forward','ac3'):
        raise ValueError('Unknown CSP method')
    domains = domains_for(clusters)
    variables = list(domains)
    stats = {'attempts': 0, 'backtracks': 0, 'events': []}
    begin = time.perf_counter()
    def record(kind, assignment, current):
        if log:
            stats['events'].append({'kind': kind, 'assignment': dict(assignment),
                                    'domains': {v: list(current[v]) for v in variables}})
    def ac3(current, assignment):
        queue = deque((x,y) for x in variables for y in variables if x != y and x not in assignment and y not in assignment)
        while queue:
            x,y = queue.popleft()
            remaining = []
            for a in current[x]:
                if any(valid(dict(assignment, **{x:a,y:b}), relic_weight) for b in current[y]):
                    remaining.append(a)
            if remaining != current[x]:
                current[x] = remaining
                record('prune', assignment, current)
                if not remaining:
                    return False
                for z in variables:
                    if z not in assignment and z not in (x,y):
                        queue.append((z,x))
        return True
    def backtrack(assignment, current):
        if len(assignment) == len(variables):
            return dict(assignment)
        remaining = [v for v in variables if v not in assignment]
        variable = remaining[0] if method == 'plain' else min(remaining, key=lambda v: sum(valid(dict(assignment, **{v:a}), relic_weight) for a in current[v]))
        for value in current[variable]:
            stats['attempts'] += 1
            new = dict(assignment, **{variable:value})
            if not valid(new, relic_weight):
                continue
            next_domains = {v: list(current[v]) for v in variables}
            next_domains[variable] = [value]
            record('assign', new, next_domains)
            possible = True
            if method in ('forward','ac3'):
                for v in remaining:
                    if v != variable:
                        next_domains[v] = [a for a in next_domains[v] if valid(dict(new, **{v:a}), relic_weight)]
                        if not next_domains[v]:
                            possible = False
                record('forward', new, next_domains)
            if possible and method == 'ac3':
                possible = ac3(next_domains, new)
            if possible:
                result = backtrack(new, next_domains)
                if result is not None:
                    return result
            stats['backtracks'] += 1
            record('backtrack', assignment, current)
        return None
    stats['assignment'] = backtrack({}, domains)
    stats['seconds'] = time.perf_counter() - begin
    return stats
