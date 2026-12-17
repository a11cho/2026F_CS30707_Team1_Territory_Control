"""Post-game cooperation measurements. The search and learner do not import this module."""

from collections import Counter, defaultdict

import numpy as np

from ..models import AGENT_IDS


TEAM_SIZE = len(AGENT_IDS) // 2
EVENT_COUNTS = ("ticks", "total_actions", "protection_attempts", "protection_opportunities", "protection_successes",
                "focus_events", "focus_participations", "focus_opportunities", "focus_decisive")
ATTEMPTS = {"protection_attempt_rate": "protection_attempts", "focus_attempt_rate": "focus_participations"}


def adjacent(left, right):
    return abs(left[0] - right[0]) + abs(left[1] - right[1]) == 1


def is_frontier(owner, team, cell):
    row, col = cell
    height, width = owner.shape
    if not (0 <= row < height and 0 <= col < width) or owner[cell] != team:
        return False
    neighbors = ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1))
    return any(0 <= r < height and 0 <= c < width and owner[r, c] != team for r, c in neighbors)


def attempt_rates(counts, total_actions):
    return {key: counts.get(numerator, 0) / total_actions if total_actions else None
            for key, numerator in ATTEMPTS.items()}


class CooperationMetrics:
    def __init__(self, state):
        self.counts = [Counter(dict.fromkeys(EVENT_COUNTS, 0)) for _ in range(2)]
        self.visits = np.zeros((6, *state.owner.shape), dtype=int)
        self.front_visits = np.zeros_like(self.visits)
        self.slots = {aid: index for index, aid in enumerate(AGENT_IDS)}
        for i, agent in enumerate(state.agents):
            if agent.alive:
                self.visits[i][agent.position] += 1

    def update(self, before, result, after):
        attacks = defaultdict(lambda: [[], []])
        captures = set()
        deaths = set()
        moves = []
        for event in result.events:
            if event.kind == "attack":
                attacks[event.position][self.slots[event.agent_id] // TEAM_SIZE].append(event.agent_id)
            elif event.kind == "capture":
                captures.add(event.position)
            elif event.kind == "death":
                deaths.add(event.agent_id)
            elif event.kind == "move":
                moves.append(event)

        living = [[a for a in before.agents if a.team == team and a.alive] for team in range(2)]
        occupied = [{a.position: a.agent_id for a in side} for side in living]
        for team, counts in enumerate(self.counts):
            counts["ticks"] += 1
            counts["total_actions"] += TEAM_SIZE
            for cell, agent_id in occupied[team].items():
                teams = attacks.get(cell, ([], []))
                own, enemy = teams[team], teams[1-team]
                if own and any(adjacent(cell, a.position) for a in living[1-team]):
                    counts["protection_attempts"] += len(own)
                available = sum(adjacent(a.position, cell) and before.tick + 1 - a.last_attack_tick >= 2
                                for a in living[team])
                if enemy and available >= len(enemy):
                    counts["protection_opportunities"] += 1
                    if cell not in captures and agent_id not in deaths and len(own) >= len(enemy):
                        counts["protection_successes"] += 1

            for cell, teams in attacks.items():
                own, enemy = teams[team], teams[1-team]
                if len(own) >= 2 and any(a.position == cell or adjacent(a.position, cell) for a in living[1-team]):
                    counts["focus_events"] += 1
                    counts["focus_participations"] += len(own)
                if before.owner[cell] == team or not enemy:
                    continue
                available = sum(adjacent(a.position, cell) and before.tick + 1 - a.last_attack_tick >= 2
                                for a in living[team])
                if available > len(enemy):
                    counts["focus_opportunities"] += 1
                    # Removing one attacker leaves an ownership-preserving tie.
                    counts["focus_decisive"] += int(cell in captures and len(own) == len(enemy) + 1)

        for i, (prior, agent) in enumerate(zip(before.agents, after.agents)):
            if agent.alive and (not prior.alive or agent.position != prior.position):
                self.visits[i][agent.position] += 1
        for event in moves:
            index = self.slots[event.agent_id]
            team = index // TEAM_SIZE
            if (event.reason == "success" and event.agent_id not in deaths
                    and is_frontier(after.owner, team, event.position)):
                self.front_visits[index][event.position] += 1

    def summary(self, team):
        visits = self.visits[team * TEAM_SIZE:(team + 1) * TEAM_SIZE]
        front = self.front_visits[team * TEAM_SIZE:(team + 1) * TEAM_SIZE]
        visitors = np.count_nonzero(front, axis=0)
        counts = self.counts[team]
        return dict(counts, **attempt_rates(counts, counts["total_actions"]),
                    visit_map=visits.tolist(), front_visit_map=front.tolist(),
                    front_tiles=int(np.count_nonzero(visitors)),
                    shared_front_tiles=int(np.count_nonzero(visitors > 1)),
                    front_tiles_per_piece=np.count_nonzero(front, axis=(1, 2)).tolist())
