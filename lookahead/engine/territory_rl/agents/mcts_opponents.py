"""Load the reference lookahead opponent and optionally extend its horizon."""

import importlib
import sys
from dataclasses import asdict

import numpy as np

from .mcts import REFLECT_JOINT, SIDES, TEAM_IDS, commands, outcome_key


def load_reference(path, module):
    sys.path.insert(0, str(path.resolve()))
    try:
        return importlib.import_module(module)
    finally:
        sys.path.pop(0)


def make_lookahead(path, depth=2):
    if type(depth) is not int or depth < 2:
        raise ValueError("lookahead depth must be an integer of at least 2")
    search = load_reference(path, "team_policy.search")
    state = importlib.import_module("team_policy.state")
    budget = search.SEARCH_BUDGETS["search_lookahead_wide"]
    deep_search = DeepLookahead(search, state) if depth > 2 else None

    def act(env, side, rng, trained_side=0):
        team = SIDES[side]
        view = state.TeamState.from_observations([env.observe(team, i) for i in range(3)],
                                                env.experiment.tile_encoding, team)
        horizon = min(depth, view.max_ticks - view.tick)
        if horizon > 2:
            index = deep_search.choose(view, rng, horizon, env.config.respawn_delay, budget)
        else:
            index = search.choose_search_action(view, rng, budget, respawn_delay=env.config.respawn_delay)
        return commands(side, index if side == 0 else REFLECT_JOINT[index])

    act.settings = dict(depth=depth, root_budget=asdict(budget), child_candidates=4, child_replies=2,
                        child_lookahead_candidates=2 if depth > 2 else 0, discount=0.8, force_entry=True)
    return act


class DeepLookahead:
    def __init__(self, search, state):
        self.search = search
        self.state_type = state.TeamState
        self.rules = importlib.import_module("team_policy.search_lookahead")

    def _view(self, env, snapshot):
        # Simulated matches already use the reference policy's canonical red coordinates.
        board = snapshot.owner.copy()
        positions = np.full((6, 2), -1, dtype=np.int64)
        ready = np.zeros(6, dtype=bool)
        waits = np.zeros(6, dtype=np.int32)
        for slot, agent in enumerate(snapshot.agents):
            if agent.alive:
                board[agent.position] = slot + 2
                positions[slot] = agent.position
                ready[slot] = snapshot.tick + 1 - agent.last_attack_tick >= 2
            elif agent.respawn_at is not None:
                waits[slot] = max(0, agent.respawn_at - snapshot.tick)
        masks = np.stack([env.action_mask(aid) for aid in TEAM_IDS[0]]).astype(bool)
        return self.state_type(board, positions, ready, waits, masks, snapshot.tick, snapshot.max_ticks, snapshot.areas)

    def choose(self, view, rng, depth, respawn_delay, budget):
        """Extend the 20×5 root search with a narrow beam of simultaneous replies."""
        root, options = self.rules._model_match(view, respawn_delay)
        mine, replies, values = self.search.search_matrix(view, rng, budget, view.choices.mask(True))
        # Paired branches share respawn and candidate order randomness at the same depth.
        seed = int(rng.integers(2**32))
        seeds = np.random.default_rng(seed).integers(0, 2**32, size=(depth - 1, 2))
        root.reset(seed=seed, options=options)
        child_budget = self.search.SearchBudget(4, 2, 0.0, budget.worst_reply_weight, lookahead_candidates=2)
        cache = {}

        def continuation(env, ply):
            snapshot = env.snapshot()
            key = ply, outcome_key(snapshot)
            if key in cache:
                return cache[key]
            state = self._view(env, snapshot)
            if state.tick + 1 == state.max_ticks:
                score = self.rules.terminal_plan(state, True)[2]
            else:
                own, enemy, matrix = self.search.search_matrix(
                    state, np.random.default_rng(seeds[ply - 1, 1]),
                    child_budget, state.choices.mask(True),
                )
                if ply + 1 < depth:
                    _, scores = score_branches(env, own, enemy, matrix, child_budget, ply)
                else:
                    scores = self.search.reply_scores(matrix, child_budget)
                score = float(scores.max())
            cache[key] = score
            return score

        def score_branches(env, own, enemy, matrix, node_budget, ply):
            estimates = self.search.reply_scores(matrix, node_budget)
            selected = np.argsort(-estimates, kind="stable")[:node_budget.lookahead_candidates]
            futures = matrix[selected].copy()
            respawn_seed = seeds[ply, 0]
            enemy_moves = [commands(1, REFLECT_JOINT[index]) for index in enemy]
            for row, candidate in enumerate(own[selected]):
                ally = commands(0, candidate)
                for column, reply in enumerate(enemy_moves):
                    branch = env.fork(np.random.default_rng(respawn_seed))
                    result = branch.step(ally | reply)
                    if result.terminated:
                        value = np.sign(result.area_after[0] - result.area_after[1])
                    else:
                        value = continuation(branch, ply + 1)
                    futures[row, column] += 0.8 * value
            return own[selected], self.search.reply_scores(futures, node_budget)

        candidates, scores = score_branches(root, mine, replies, values, budget, 0)
        return int(rng.choice(candidates[np.isclose(scores, scores.max(), rtol=0, atol=1e-9)]))
