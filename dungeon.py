"""Shared dungeon environment (Option 2). Coordinates are (floor, row, col)."""
import random

COST = {'.': 1, 'M': 3, 'T': 5, 'S': 1, 'R': 1, 'E': 1}
LEVELS = {'easy': (0.10, 0.06), 'medium': (0.18, 0.12), 'hard': (0.25, 0.20)}

class Dungeon:
    def __init__(self, seed=1, difficulty='easy'):
        self.seed = seed
        self.difficulty = difficulty
        self.size = 12
        self.start = (0, 0, 0)
        self.exit = (0, 0, 0)
        self.stairs = [(0, 11, 11), (1, 0, 0)]
        self.relics = [(0, 5, 11), (1, 11, 11)]
        self.grid = []
        rng = random.Random(seed)
        walls, traps = LEVELS[difficulty]
        for floor in range(2):
            board = []
            for row in range(self.size):
                line = []
                for col in range(self.size):
                    n = rng.random()
                    tile = '#' if n < walls else 'T' if n < walls + traps else 'M' if n < walls + traps + .18 else '.'
                    # Preserve connected routes around the edge and through the center.
                    if row in (0, 11) or col in (0, 11) or (row == 5 and col in (4, 5, 6)):
                        if tile == '#':
                            tile = '.'
                    line.append(tile)
                board.append(line)
            self.grid.append(board)
        self.grid[0][0][0] = 'E'
        for f, r, c in self.stairs:
            self.grid[f][r][c] = 'S'
        for f, r, c in self.relics:
            self.grid[f][r][c] = 'R'

    def tile(self, position):
        f, r, c = position
        return self.grid[f][r][c]

    def guardian_positions(self, turn):
        # One guardian per floor on a short, repeatable patrol.
        return [(f, 5, 4 + turn % 3) for f in range(2)]

    def neighbors(self, position, blocked=()):
        f, r, c = position
        choices = [(f, r-1, c), (f, r+1, c), (f, r, c-1), (f, r, c+1)]
        if position in self.stairs:
            choices.append(self.stairs[1 - f])
        return [p for p in choices if 0 <= p[1] < self.size and 0 <= p[2] < self.size
                and self.tile(p) != '#' and p not in blocked]

    def positions(self):
        return [(f,r,c) for f in range(2) for r in range(self.size)
                for c in range(self.size) if self.tile((f,r,c)) != '#']

    def display(self):
        for f, board in enumerate(self.grid):
            print('Floor', f+1)
            for row in board:
                print(' '.join(row))
