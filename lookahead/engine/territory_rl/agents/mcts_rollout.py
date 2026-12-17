"""Fast simultaneous frontier policy used to finish a sampled search line."""

from collections import deque
from functools import lru_cache

from ..models import Action


MOVES = (Action.UP, Action.DOWN, Action.LEFT, Action.RIGHT)
ATTACKS = (Action.ATTACK_UP, Action.ATTACK_DOWN, Action.ATTACK_LEFT, Action.ATTACK_RIGHT)


@lru_cache(maxsize=16)
def neighbors(height, width):
    board = []
    for row in range(height):
        for col in range(width):
            edges = []
            for move, attack in zip(MOVES, ATTACKS):
                r, c = move.target((row, col))
                if 0 <= r < height and 0 <= c < width:
                    edges.append((r * width + c, move, attack))
            board.append(tuple(edges))
    return tuple(board)


def frontier_commands(state, rng):
    """Attack adjacent enemy land, otherwise move toward the nearest open frontier."""
    height, width = state.owner.shape
    edges = neighbors(height, width)
    board = state.owner.ravel().tolist()
    occupied = {a.position[0] * width + a.position[1] for a in state.agents if a.alive}
    actions = {}
    for agent in state.agents:
        if not agent.alive:
            continue
        start = agent.position[0] * width + agent.position[1]
        enemy = [(cell, attack) for cell, _, attack in edges[start] if board[cell] != agent.team]
        if enemy:
            if state.tick + 1 - agent.last_attack_tick >= 2:
                targets = [attack for cell, attack in enemy if cell in occupied] or [attack for _, attack in enemy]
                actions[agent.agent_id] = targets[int(rng.integers(len(targets)))]
            continue
        seen = {start} | occupied
        queue = deque()
        candidates = list(edges[start])
        if candidates:
            offset = int(rng.integers(len(candidates)))
            candidates = candidates[offset:] + candidates[:offset]
        for cell, direction, _ in candidates:
            if cell not in seen and board[cell] == agent.team:
                seen.add(cell)
                queue.append((cell, direction))
        while queue:
            cell, direction = queue.popleft()
            if any(board[target] != agent.team for target, _, _ in edges[cell]):
                actions[agent.agent_id] = direction
                break
            for target, _, _ in edges[cell]:
                if target not in seen and board[target] == agent.team:
                    seen.add(target)
                    queue.append((target, direction))
    return actions


def finish_rollout(env, state, rng):
    ticks = 0
    while not state.terminated:
        env.step(frontier_commands(state, rng))
        state = env.snapshot()
        ticks += 1
    return state, ticks
