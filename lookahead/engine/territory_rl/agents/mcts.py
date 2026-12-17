"""Simultaneous-move MCTS over three-command team actions."""

from dataclasses import dataclass, field
from math import isqrt, sqrt

import numpy as np

from ..models import AGENT_IDS, Action
from .mcts_rollout import finish_rollout


SIDES = ("red", "blue")
TEAM_IDS = (AGENT_IDS[:3], AGENT_IDS[3:])
ACTIONS = tuple(Action)
JOINT = np.indices((len(ACTIONS),) * 3).reshape(3, -1).T.copy()
REFLECT = np.array([0, 1, 2, 4, 3, 5, 6, 8, 7])
REFLECT_JOINT = REFLECT[JOINT] @ np.array([81, 9, 1])
CANONICAL = (np.arange(len(JOINT)), REFLECT_JOINT)
OFFSETS = np.array([(0, 0), *(a.target((0, 0)) for a in ACTIONS[1:])])
MOVE = (0 < JOINT) & (JOINT < Action.ATTACK_UP.index)
ATTACK = JOINT >= Action.ATTACK_UP.index
SLOTS = np.arange(3)


def commands(team, index):
    return {aid: ACTIONS[action] for aid, action in zip(TEAM_IDS[team], JOINT[index])}


def greedy_action(scores, team):
    indices = CANONICAL[team]
    return int(indices[scores[indices].argmax()])


def legal_actions(env, team):
    masks = np.array([env.action_mask(aid) for aid in TEAM_IDS[team]])
    return np.flatnonzero(masks[SLOTS, JOINT].all(axis=1))


def result_value(state):
    return float((state.areas[0] > state.areas[1]) - (state.areas[0] < state.areas[1]))


def area_value(state):
    gap = (state.areas[0] - state.areas[1]) / state.owner.size
    return float(np.tanh(2.0 * gap))


def tactical_prior(state, team, actions):
    """Rank actions using territory and exposure at the current frontier."""
    allies = state.agents[team * 3:team * 3 + 3]
    enemies = state.agents[(1 - team) * 3:(1 - team) * 3 + 3]
    enemy_cells = np.argwhere(state.owner != team)
    if not len(enemy_cells):
        return np.full(len(actions), 1 / len(actions))
    positions = np.array([agent.position for agent in allies])
    targets = positions[:, None, :] + OFFSETS
    targets = np.clip(targets, 0, np.array(state.owner.shape) - 1)
    rows, cols = targets[..., 0], targets[..., 1]
    enemy_land = state.owner[rows, cols] != team
    distance = np.abs(targets[:, :, None] - enemy_cells).sum(axis=-1).min(axis=-1)
    ready_threat = np.zeros(state.owner.shape, dtype=np.int8)
    occupied_enemy = np.zeros(state.owner.shape, dtype=bool)
    occupied_ally = np.zeros(state.owner.shape, dtype=bool)
    for ally in allies:
        if ally.alive:
            occupied_ally[ally.position] = True
    for enemy in enemies:
        if enemy.alive:
            occupied_enemy[enemy.position] = True
            if state.tick + 1 - enemy.last_attack_tick >= 2:
                for r, c in np.array(enemy.position) + OFFSETS[1:5]:
                    if 0 <= r < state.owner.shape[0] and 0 <= c < state.owner.shape[1]:
                        ready_threat[r, c] += 1

    threat = ready_threat[rows, cols]
    scores = np.zeros((3, 9))
    scores[:, 1:5] = (0.75 * (distance[:, :1] - distance[:, 1:5]) - 0.25
                       - 0.55 * threat[:, 1:5] - 0.35 * occupied_ally[rows[:, 1:5], cols[:, 1:5]])
    scores[:, 5:] = np.where(enemy_land[:, 5:],
                             1.55 + 1.1 * occupied_enemy[rows[:, 5:], cols[:, 5:]] - 0.8 * threat[:, 5:],
                             np.where(occupied_ally[rows[:, 5:], cols[:, 5:]] & (threat[:, 5:] > 0),
                                      1.25, -0.9))
    joint = JOINT[actions]
    destinations = targets[SLOTS, joint]
    summed = scores[SLOTS, joint].sum(axis=1)
    moves, attacks = MOVE[actions], ATTACK[actions]
    equal = (destinations[:, :, None] == destinations[:, None, :]).all(axis=-1)
    hits = (equal & attacks[:, None, :]).sum(axis=-1)
    entry = moves & enemy_land[SLOTS, joint]
    safe = hits > threat[SLOTS, joint]
    summed += np.where(entry, np.where(safe, 0.85, -4.0), 0.0).sum(axis=1)
    same_mover = equal & moves[:, :, None] & moves[:, None, :]
    summed -= 2.0 * np.triu(same_mover, k=1).sum(axis=(1, 2))
    summed -= 0.65 * ((hits > 1) & attacks & (hits > threat[SLOTS, joint] + 1)).sum(axis=1)
    probabilities = np.exp((summed - summed.max()) / 0.95)
    return probabilities / probabilities.sum()


def attack_matrix(state, team, actions):
    shape = state.owner.shape
    positions = np.array([a.position for a in state.agents[team * 3:team * 3 + 3]])
    attack = ATTACK[actions]
    rows, cols = (positions + OFFSETS[JOINT[actions]])[attack].T
    counts = np.zeros((len(actions), state.owner.size), dtype=np.int8)
    np.add.at(counts, (np.nonzero(attack)[0], rows * shape[1] + cols), 1)
    return counts


def post_attack_owner(state, red, blue):
    positive = red[:, None, :] > blue[None, :, :]
    draws = red[:, None, :] == blue[None, :, :]
    return positive | (draws & (state.owner.ravel() == 0))


def rerank(state, choices, priors):
    """Use one-ply robust territory estimates to order candidates at the root."""
    indices, arrays = [], []
    for team, (actions, prior) in enumerate(zip(choices, priors)):
        canonical = actions if team == 0 else REFLECT_JOINT[actions]
        order = np.lexsort((canonical, -prior))
        profiles = attack_matrix(state, team, actions)
        _, distinct = np.unique(profiles[order], return_index=True, axis=0)
        varied = order[np.sort(distinct)[:12]]
        selected = np.concatenate((varied, order[~np.isin(order, varied)]))[:24]
        indices.append(selected)
        arrays.append(profiles[selected])
    red_territory = post_attack_owner(state, *arrays)
    worth = 2 * red_territory.sum(axis=2).astype(float) - state.owner.size
    for agent in state.agents:
        if agent.alive:
            cell = np.ravel_multi_index(agent.position, state.owner.shape)
            worth += 0.7 * np.where(red_territory[:, :, cell], 1, -1)
    # Only change the order of shortlisted moves. The remaining legal moves can widen later.
    for selected, prior, values in zip(indices, priors, (worth, -worth.T)):
        robust = 0.65 * values.mean(axis=1) + 0.35 * values.min(axis=1)
        prior[selected] *= np.exp(0.7 * (robust - robust.min()))
        prior /= prior.sum()


def regret_strategy(regret):
    positive = np.maximum(0, regret)
    total = positive.sum()
    if total == 0:
        return np.full(len(regret), 1 / len(regret))
    return positive / total


def final_tick_policy(env, state, rng):
    """At the horizon enumerate all distinct attacks, then solve the zero-sum payoff."""
    candidates, profiles = [], []
    for team in range(2):
        actions = legal_actions(env, team)
        canonical = actions if team == 0 else REFLECT_JOINT[actions]
        actions = actions[canonical.argsort()]
        counts, index = np.unique(attack_matrix(state, team, actions), return_index=True, axis=0)
        candidates.append(actions[index])
        profiles.append(counts)
    gap = 2 * post_attack_owner(state, *profiles).sum(axis=2) - state.owner.size
    values = np.sign(gap).astype(float)
    lower = values.min(axis=1)
    upper = values.max(axis=0)
    if lower.max() == upper.min():
        best_red = np.flatnonzero(lower == lower.max())
        best_blue = np.flatnonzero(upper == upper.min())
        r = rng.choice(best_red[gap.mean(axis=1)[best_red] == gap.mean(axis=1)[best_red].max()])
        b = rng.choice(best_blue[gap.mean(axis=0)[best_blue] == gap.mean(axis=0)[best_blue].min()])
        policies = np.eye(1, len(lower), int(r))[0], np.eye(1, len(upper), int(b))[0]
    else:
        regret = [np.zeros(len(lower)), np.zeros(len(upper))]
        total = [np.zeros(len(lower)), np.zeros(len(upper))]
        for _ in range(256):
            red, blue = (regret_strategy(x) for x in regret)
            red_values, blue_values = values @ blue, -red @ values
            regret[0] += red_values - red @ red_values
            regret[1] += blue_values - blue @ blue_values
            total[0] += red
            total[1] += blue
        policies = total[0] / 256, total[1] / 256
    result = np.zeros((2, len(JOINT)), dtype=np.float32)
    for team, (actions, policy) in enumerate(zip(candidates, policies)):
        result[team, actions] = policy
    return result


@dataclass(frozen=True)
class SearchConfig:
    simulations: int = 64
    depth: int = 8
    exploration: float = 0.9
    initial_actions: int = 4
    widening: float = 0.85
    tactical_root: bool = False
    policy_weight: float = 0.85
    value_weight: float = 1.0
    terminal_rollout: bool = False

    def __post_init__(self):
        if min(self.simulations, self.depth, self.initial_actions) < 1:
            raise ValueError("simulations, depth and initial actions must be positive")
        if self.exploration <= 0 or self.widening <= 0:
            raise ValueError("exploration and widening must be positive")
        if not 0 <= self.policy_weight <= 1 or not 0 <= self.value_weight <= 1:
            raise ValueError("network weights must be between zero and one")


@dataclass
class Bandit:
    actions: np.ndarray
    prior: np.ndarray
    visits: np.ndarray = field(init=False)
    totals: np.ndarray = field(init=False)

    def __post_init__(self):
        self.visits = np.zeros(len(self.actions), dtype=np.int32)
        self.totals = np.zeros(len(self.actions))

    def select(self, config, visits, value):
        limit = min(len(self.actions), config.initial_actions + int(config.widening * isqrt(visits)))
        counts = self.visits[:limit]
        prior = self.prior[:limit]
        mean = np.divide(self.totals[:limit], counts, out=np.full(limit, value), where=counts > 0)
        scores = mean + config.exploration * prior * sqrt(visits + 1) / (prior.sum() * (1 + counts))
        return int(scores.argmax())


@dataclass
class Node:
    sides: tuple[Bandit, Bandit]
    value: float
    visits: int = 0
    outcomes: dict = field(default_factory=dict)


def outcome_key(state):
    """Distinguish random respawn outcomes for the same pair of commands."""
    return state.owner.tobytes(), tuple((a.position, a.alive, a.last_attack_tick, a.respawn_at)
                                      for a in state.agents)


class MCTS:
    def __init__(self, config=None, model=None):
        self.config = config or SearchConfig()
        self.model = model
        self.reset_stats()

    def reset_stats(self):
        self.stats = dict(decisions=0, simulations=0, tree_steps=0, max_tree_depth=0,
                          terminal_tree=0, terminal_rollouts=0, rollout_ticks=0, endgame_solutions=0)

    def _node(self, env, state, rng=None, *, root=False):
        value = 0.0 if self.config.terminal_rollout else area_value(state)
        logits = None
        if self.model is not None:
            logits, network_value = self.model(state)
            value += self.config.value_weight * (network_value - value)
        choices, priors = [], []
        for team in range(2):
            actions = legal_actions(env, team)
            prior = tactical_prior(state, team, actions)
            if logits is not None and self.config.policy_weight:
                scores = logits[team, actions]
                learned = np.exp(scores - scores.max())
                prior += self.config.policy_weight * (learned / learned.sum() - prior)
            prior = 0.98 * prior + 0.02 / len(prior)
            if rng is not None and len(prior) > 1:
                prior = 0.85 * prior + 0.15 * rng.dirichlet(np.full(len(prior), 12 / len(prior)))
            choices.append(actions)
            priors.append(prior)
        if root and self.config.tactical_root:
            rerank(state, choices, priors)
        sides = []
        for team, (actions, prior) in enumerate(zip(choices, priors)):
            # Sort ties by the same canonical action IDs for both sides.
            canonical = actions if team == 0 else REFLECT_JOINT[actions]
            order = np.lexsort((canonical, -prior))
            sides.append(Bandit(actions[order], prior[order]))
        return Node(tuple(sides), float(value))

    def search(self, env, rng, *, explore=False):
        """Return world-oriented visit distributions for both sides at this tick."""
        state = env.snapshot()
        if state.terminated:
            raise ValueError("cannot search a finished match")
        self.stats["decisions"] += 1
        if self.config.tactical_root and state.tick + 1 == state.max_ticks:
            self.stats["endgame_solutions"] += 1
            return final_tick_policy(env, state, rng)
        root = self._node(env, state, rng if explore else None, root=True)
        for seed in rng.integers(0, 2**32, size=self.config.simulations):
            simulation_rng = np.random.default_rng(seed)
            simulation = env.fork(simulation_rng)
            path = []
            node = root
            for depth in range(self.config.depth):
                red, blue = node.sides
                r = red.select(self.config, node.visits, node.value)
                b = blue.select(self.config, node.visits, -node.value)
                path.append((node, r, b))
                simulation.step(commands(0, red.actions[r]) | commands(1, blue.actions[b]))
                after = simulation.snapshot()
                if after.terminated:
                    value = result_value(after)
                    break
                key = r, b, outcome_key(after)
                child = node.outcomes.get(key)
                if child is None:
                    child = self._node(simulation, after)
                    node.outcomes[key] = child
                    value = child.value
                    break
                node = child
                value = node.value
            self.stats["simulations"] += 1
            self.stats["tree_steps"] += len(path)
            self.stats["max_tree_depth"] = max(self.stats["max_tree_depth"], len(path))
            if after.terminated:
                self.stats["terminal_tree"] += 1
            elif self.config.terminal_rollout:
                rollout_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 1]))
                terminal, ticks = finish_rollout(simulation, after, rollout_rng)
                value = result_value(terminal)
                self.stats["terminal_rollouts"] += 1
                self.stats["rollout_ticks"] += ticks
            for parent, r, b in path:
                parent.visits += 1
                red, blue = parent.sides
                red.visits[r] += 1
                blue.visits[b] += 1
                red.totals[r] += value
                blue.totals[b] -= value
        distribution = np.zeros((2, len(JOINT)), dtype=np.float32)
        for team, side in enumerate(root.sides):
            distribution[team, side.actions] = side.visits / root.visits
        return distribution

    def act(self, env, team, rng, *, sample=False):
        """Select all three world-oriented commands for one team from a tick-start state."""
        if team not in (0, 1):
            raise ValueError("team must be 0 (red) or 1 (blue)")
        distribution = self.search(env, rng)[team]
        if sample or (self.config.tactical_root and env.tick + 1 == env.config.max_ticks):
            policy = distribution.astype(np.float64)
            index = rng.choice(len(JOINT), p=policy / policy.sum())
        else:
            index = greedy_action(distribution, team)
        return commands(team, index)
