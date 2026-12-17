"""Paired training and evaluation settings for the 800-tick run."""

TRAINING_SEEDS = (7,)
TRAINING_GAMES = 480
DEPTHS = (4, 2)
SEARCH_SEEDS = tuple(range(43008, 43016))
MASKING_SEEDS = tuple(range(681000, 681016))
MAX_TICKS = 800
