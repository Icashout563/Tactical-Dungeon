"""UCS and A*; logs are available for the dashboard."""
import heapq
import time
from dungeon import COST


def manhattan(dungeon, node, goal):
    def distance(a, b):
        return abs(a[1]-b[1]) + abs(a[2]-b[2])
    if node[0] == goal[0]:
        return distance(node, goal)
    return distance(node, dungeon.stairs[node[0]]) + 1 + distance(dungeon.stairs[goal[0]], goal)


def terrain_heuristic(dungeon, goal):
    # Reverse shortest paths on a relaxed map: traps cost 1, no guardians.
    # A reverse edge costs the price of entering the forward destination.
    distances = {goal: 0}
    frontier = [(0, goal)]
    while frontier:
        cost, node = heapq.heappop(frontier)
        if cost != distances[node]:
            continue
        step = 1 if dungeon.tile(node) == 'T' else COST[dungeon.tile(node)]
        for previous in dungeon.neighbors(node):
            new_cost = cost + step
            if new_cost < distances.get(previous, float('inf')):
                distances[previous] = new_cost
                heapq.heappush(frontier, (new_cost, previous))
    return distances


def solve(dungeon, start, goal, method='ucs', blocked=(), log=False):
    begin = time.perf_counter()
    if method not in ('ucs', 'manhattan', 'terrain'):
        raise ValueError('Unknown search method')
    relaxed = terrain_heuristic(dungeon, goal) if method == 'terrain' else {}
    def heuristic(node):
        if method == 'ucs':
            return 0
        if method == 'manhattan':
            return manhattan(dungeon, node, goal)
        return relaxed.get(node, float('inf'))
    frontier = [(heuristic(start), 0, start)]
    best = {start: 0}
    parents = {start: None}
    explored = set()
    generated = 1
    expanded = 0
    largest = 1
    events = []
    path = []
    def route(node):
        result = []
        while node is not None:
            result.append(node)
            node = parents[node]
        return result[::-1]
    while frontier:
        f, g, node = heapq.heappop(frontier)
        if g != best[node]:
            continue
        explored.add(node)
        expanded += 1
        if node == goal:
            path = route(node)
        else:
            for nxt in dungeon.neighbors(node, blocked):
                new_g = g + COST[dungeon.tile(nxt)]
                if new_g < best.get(nxt, float('inf')):
                    best[nxt] = new_g
                    parents[nxt] = node
                    heapq.heappush(frontier, (new_g + heuristic(nxt), new_g, nxt))
                    generated += 1
        active = {n for _, c, n in frontier if best[n] == c}
        largest = max(largest, len(active))
        if log:
            events.append({'node': node, 'g': g, 'h': heuristic(node), 'f': f,
                           'frontier': sorted(active), 'explored': sorted(explored), 'path': route(node)})
        if path:
            break
    return {'path': path, 'cost': best[goal] if path else float('inf'), 'expanded': expanded,
            'generated': generated, 'max_frontier': largest, 'seconds': time.perf_counter()-begin,
            'events': events}


def consistent(dungeon, goal):
    h = terrain_heuristic(dungeon, goal)
    for node in h:
        for nxt in dungeon.neighbors(node):
            cost = COST[dungeon.tile(nxt)]
            if h[node] > cost + h[nxt] or manhattan(dungeon,node,goal) > cost + manhattan(dungeon,nxt,goal):
                return False
        if h[node] < manhattan(dungeon, node, goal):
            return False
    return h[goal] == 0
