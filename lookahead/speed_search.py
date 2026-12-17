"""Optional native kernels for the pinned Lookahead candidate and BFS calculations."""

from ctypes import CDLL, c_int
from functools import lru_cache

import numpy as np
from numpy.ctypeslib import ndpointer


def activate(library):
    """Retain the planner, engine, candidate order and RNG in the archived code."""
    from team_policy import search, search_lookahead, state, teacher
    from team_policy.cooperation_scenes import neighbors

    lib = CDLL(str(library))
    u8 = ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    i64 = ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
    i32 = ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    f64 = ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.joint_choices.argtypes = [u8, c_int, c_int, i64, u8, u8, i64, u8, u8]
    lib.candidate_counts.argtypes = [u8, c_int, c_int, i64, u8, i64, i64, c_int, i32]
    lib.frontier_distances.argtypes = [u8, c_int, c_int, c_int, i32]
    lib.tactical_values.argtypes = [u8, c_int, c_int, i64, c_int, i64, c_int, i64, c_int, f64]
    lib.joint_choices.restype = lib.candidate_counts.restype = lib.frontier_distances.restype = None
    lib.tactical_values.restype = None

    def choices(view):
        legal = np.empty(len(state.JOINT_ACTIONS), dtype=np.uint8)
        entry = np.empty_like(state.JOINT_MOVES, dtype=np.uint8)
        lib.joint_choices(
            np.ascontiguousarray(view.board, dtype=np.uint8), *view.board.shape,
            np.ascontiguousarray(view.positions, dtype=np.int64),
            np.ascontiguousarray(view.ready, dtype=np.uint8),
            np.ascontiguousarray(view.action_masks, dtype=np.uint8),
            np.ascontiguousarray(view.targets, dtype=np.int64), legal, entry,
        )
        return state.JointChoices(legal.view(bool), entry.view(bool))

    def scores(view, candidates, *, defensive=False):
        counts = np.empty((len(candidates), 7), dtype=np.int32)
        lib.candidate_counts(
            np.ascontiguousarray(view.board, dtype=np.uint8), *view.board.shape,
            np.ascontiguousarray(view.positions, dtype=np.int64),
            np.ascontiguousarray(view.ready, dtype=np.uint8),
            np.ascontiguousarray(view.targets, dtype=np.int64),
            np.ascontiguousarray(candidates, dtype=np.int64), len(candidates), counts,
        )
        capture, occupied, cover, advance, wasted, hits, moves = counts.T
        return (capture + 1.2 * occupied + (1.8 if defensive else 0.75) * cover
                + 0.24 * advance - 0.2 * wasted + 0.02 * hits - 0.01 * moves)

    previous_frontier = teacher.frontier_distances

    @lru_cache(maxsize=4096)
    def cached_frontier(board, height, width, team):
        result = np.empty((height, width), dtype=np.int32)
        lib.frontier_distances(np.frombuffer(board, dtype=np.uint8), height, width, team, result)
        return {cell: int(result[cell]) for cell in np.ndindex(result.shape) if result[cell] >= 0}

    def frontier(owner, team, adjacent):
        if adjacent is not neighbors(*owner.shape):
            return previous_frontier(owner, team, adjacent)
        return cached_frontier(np.ascontiguousarray(owner, dtype=np.uint8).tobytes(), *owner.shape, team)

    def matrix(view, rng, budget, mask):
        mine = search.shortlist(view, mask, budget.candidates, rng)
        if budget.replies == 1:
            replies = [0]
        else:
            other = search.opponent_view(view)
            replies = search.shortlist(other, other.choices.legal, budget.replies, rng)
        values = np.empty((len(mine), len(replies)), dtype=np.float64)
        owner = np.ascontiguousarray((view.board == 1) | (view.board >= 5), dtype=np.uint8)
        lib.tactical_values(
            owner, *owner.shape, np.ascontiguousarray(view.positions, dtype=np.int64), view.areas[0],
            np.ascontiguousarray(mine, dtype=np.int64), len(mine),
            np.ascontiguousarray(replies, dtype=np.int64), len(replies), values,
        )
        return mine, replies, values

    state.joint_choices = choices
    search.cooperative_scores = teacher.cooperative_scores = scores
    teacher.frontier_distances = frontier
    search.search_matrix = search_lookahead.search_matrix = matrix
