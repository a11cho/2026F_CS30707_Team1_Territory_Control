"""환경과 공통 학습 계획을 연결합니다. 정책은 자기 진영의 관측 방향을 사용합니다."""

from dataclasses import asdict
import numpy as np
import torch

from territory_rl.agent import AgentState
from territory_rl.config import ExperimentConfig, GameConfig
from territory_rl.controller import FrontierController, RandomController
from territory_rl.environment import TerritoryEnvironment
from territory_rl.models import Action

SIDES = ("red", "blue")
TEAM_SIZE = 3
OWN_FEATURES = 6
PEER_FEATURES = 6
MIRRORED = {
    Action.LEFT: Action.RIGHT, Action.RIGHT: Action.LEFT,
    Action.ATTACK_LEFT: Action.ATTACK_RIGHT, Action.ATTACK_RIGHT: Action.ATTACK_LEFT,
}


def reflect(action, side):
    # 반사 변환은 자기 역함수입니다.
    return MIRRORED.get(action, action) if side else action


def episode_spec(seed, episode):
    """네 실험이 완료 순서와 관계없이 같은 경기 번호에서 같은 난수를 사용합니다."""
    seeds = np.random.SeedSequence([seed, episode]).generate_state(5)
    opponent = ("random", "expand")[int(seeds[0]) % 2]
    return opponent, int(seeds[1]), [int(value) for value in seeds[2:]]


class Match:
    def __init__(self, config, strategy, gap_weight, episode):
        game = GameConfig(**config["game"])
        reward = config["reward"]
        experiment = ExperimentConfig(
            decision_strategy=strategy, reward_mode="team",
            reward_signal_mask=(0, int(gap_weight != 0), 1), gap_weight=gap_weight,
            win_reward=reward["win"], draw_reward=reward["draw"], loss_reward=reward["loss"],
            observation_window_size=2 * max(game.height, game.width) - 1,
        )
        self.episode = episode
        self.side = episode % 2
        self.team = SIDES[self.side]
        self.enemy = SIDES[1 - self.side]
        self.learners = [f"{self.team}_{i}" for i in range(TEAM_SIZE)]
        self.opponent, self.seed, bot_seeds = episode_spec(config["training"]["seed"], episode)
        controller = RandomController if self.opponent == "random" else FrontierController
        self.bots = [controller(seed) for seed in bot_seeds]
        self.env = TerritoryEnvironment(game, experiment)
        self.state = self.env.reset(self.seed)
        self.return_sum = 0.0

    def begin(self):
        self.env.begin_decision()
        self.bot_actions = [bot.act(self.env.observe_agent_view(self.enemy, index))
                            for index, bot in enumerate(self.bots)]
        if self.side == 1:
            self.submit_bots()

    def submit_bots(self):
        for index, action in enumerate(self.bot_actions):
            self.env.agent_session(self.enemy, index).submit_action(action)

    def publish(self, index, action_index):
        world = reflect(Action.from_index(action_index), self.side)
        session = self.env.agent_session(self.team, index)
        session.submit_action(self.env.action_to_observation(world))

    def committed(self, index):
        return self.env.agent_session(self.team, index).observe()["team_actions"]

    def finish(self):
        if self.side == 0:
            self.submit_bots()
        result = self.env.finish_decision_round()
        self.state = self.env.snapshot()
        rewards = [result.rewards[aid] for aid in self.learners]
        self.return_sum += rewards[0]
        return result, rewards

    def episode_row(self, result):
        own = int(self.state.areas[self.side])
        enemy = int(self.state.areas[1 - self.side])
        return {
            "episode": self.episode + 1, "game_seed": self.seed,
            "side": self.team, "opponent": self.opponent, "ticks": self.state.tick,
            "own_area": own, "enemy_area": enemy, "final_gap": own - enemy,
            "outcome": "win" if own > enemy else "loss" if own < enemy else "draw",
            "termination": ",".join(result.termination_reasons), "team_return": self.return_sum,
        }

    def checkpoint(self):
        # 환경에는 아직 RNG 저장 API가 없어 경계에서 비트 생성기 상태를 함께 저장합니다.
        return {
            "episode": self.episode, "tick": self.state.tick, "owner": self.state.owner.tolist(),
            "agents": [dict(asdict(agent), last_action=int(agent.last_action)) for agent in self.state.agents],
            "environment_rng": self.env._rng.bit_generator.state,
            "bot_rngs": [bot.rng.bit_generator.state for bot in self.bots],
            "team_return": self.return_sum,
        }

    @classmethod
    def restore(cls, config, strategy, gap_weight, saved):
        match = cls(config, strategy, gap_weight, saved["episode"])
        options = {"owner": np.asarray(saved["owner"], dtype=np.int8),
                   "agents": [AgentState(**fields) for fields in saved["agents"]],
                   "tick": saved["tick"]}
        match.state = match.env.reset(match.seed, options=options)
        match.env._rng.bit_generator.state = saved["environment_rng"]
        for bot, state in zip(match.bots, saved["bot_rngs"], strict=True):
            bot.rng.bit_generator.state = state
        match.return_sum = saved["team_return"]
        return match


def features(match):
    """팀 공통 방향으로 raw 지도, 본인 상태, 다른 개체 상태, 합법 행동을 인코딩합니다."""
    state, side = match.env.observe(match.team, 0), match.side
    height, width = state.owner.shape
    grid = state.owner == side
    if side:
        grid = grid[:, ::-1]

    def status(agent):
        return (float(agent.alive), float(agent.alive and state.tick + 1 - agent.last_attack_tick >= 2),
                max(0, (agent.respawn_at or 0) - state.tick) / state.max_ticks)

    own, peers, masks = [], [], []
    for me in state.agents:
        if me.team != side:
            continue
        row, col = me.position
        own.append((row / (height - 1), (width - 1 - col if side else col) / (width - 1),
                    1 - state.tick / state.max_ticks, *status(me)))
        entities = []
        for agent in state.agents:
            if agent.agent_id == me.agent_id:
                continue
            dr, dc = (agent.position[0] - row, agent.position[1] - col) if agent.alive else (0, 0)
            entities.append((dr / (height - 1), (-dc if side else dc) / (width - 1),
                             1 if agent.team == side else -1, *status(agent)))
        peers.append(entities)
        mask = match.env.action_mask(me.agent_id)
        masks.append([mask[reflect(action, side).index] for action in Action])
    return (torch.from_numpy(np.tile(grid.ravel(), (TEAM_SIZE, 1)).astype(np.float32)),
            torch.tensor(own, dtype=torch.float32), torch.tensor(peers, dtype=torch.float32),
            torch.tensor(masks, dtype=torch.bool))

