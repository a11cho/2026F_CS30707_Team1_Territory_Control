import numpy as np
from .models import AGENT_IDS, Action, StateSnapshot


def rotate_action(action, quarter_turns):
    """이동/공격을 시계 방향 90도 단위로 회전한다. 음수는 역변환이다."""
    action = Action.parse(action)
    if action == Action.NOOP:
        return action
    directions = ((Action.ATTACK_UP, Action.ATTACK_RIGHT, Action.ATTACK_DOWN, Action.ATTACK_LEFT)
                  if action.is_attack else (Action.UP, Action.RIGHT, Action.DOWN, Action.LEFT))
    return directions[(directions.index(action) + quarter_turns) % len(directions)]


def rotate_action_mask(mask, quarter_turns):
    """실제 맵 방향 마스크를 관측 방향으로 옮긴다."""
    rotated = np.empty_like(mask)
    for action in Action:
        rotated[rotate_action(action, quarter_turns).index] = mask[action.index]
    return rotated


def reflect_action(action, side):
    """Translate between world actions and a team's left-to-right board."""
    if side == 0:
        return action
    return {Action.LEFT: Action.RIGHT, Action.RIGHT: Action.LEFT,
            Action.ATTACK_LEFT: Action.ATTACK_RIGHT, Action.ATTACK_RIGHT: Action.ATTACK_LEFT}.get(action, action)


def team_ownership(state, side):
    """Flatten ownership with the requesting team's starting side on the left."""
    grid = state.owner == side
    return (grid if side == 0 else np.fliplr(grid)).astype(np.float32).ravel()


def raw_team_features(state, side):
    """Build SL-RL inputs using the information visible on a full board."""
    height, width = state.owner.shape
    tick_scale = state.max_ticks

    def status(agent):
        ready = agent.alive and state.tick + 1 - agent.last_attack_tick >= 2
        wait = max(0, (agent.respawn_at or 0) - state.tick)
        return [float(agent.alive), float(ready), wait / tick_scale]

    own, others = [], []
    for me in state.agents:
        if me.team != side:
            continue
        row, column = me.position
        own.append([row / (height - 1), (width - 1 - column if side else column) / (width - 1),
                    1 - state.tick / tick_scale, *status(me)])
        entities = []
        for agent in state.agents:
            if agent.agent_id == me.agent_id:
                continue
            # Other agents' last positions are hidden while they are dead.
            dr, dc = (agent.position[0] - row, agent.position[1] - column) if agent.alive else (0, 0)
            entities.append([dr / (height - 1), (-dc if side else dc) / (width - 1),
                             1 if side == agent.team else -1, *status(agent)])
        others.append(entities)
    board = np.tile(team_ownership(state, side), (len(own), 1))
    return board, np.asarray(own, np.float32), np.asarray(others, np.float32)


def build_observation(snapshot: StateSnapshot) -> StateSnapshot:
    """정책의 관측 진입점에 환경이 만든 스냅샷을 전달한다."""
    # 원래 agent_view의 방식을 사용하려 했으나 reward is enough의 social intelligence만을
    # 관찰함에 있어서는 (기타 능력의 발현 제외) 제한적이고 목적에 맞지 않다 판단하여
    # snapshot을 바로 사용하는 것으로 변경하였다.
    return snapshot


def build_agent_view(snapshot, aid, experiment, strategy, action_mask, context, rotation):
    """자기 중심 타일맵·아군 행동·보조 정보를 독립적인 배열로 반환한다.

    position은 사망 중에도 유지된다. 격자에는 생존자만 그린다.
    에이전트 배열/행동 슬롯은 팀 내 번호순이며 모든 방향은 관측 좌표계다.
    """
    states = {a.agent_id: a for a in snapshot.agents}
    me = states[aid]
    ordered = [states[key] for team in (me.team, 1-me.team)
               for key in AGENT_IDS if states[key].team == team]
    encoding = experiment.tile_encoding
    size = experiment.observation_window_size
    center = size // 2
    tilemap = np.full((size, size), encoding.outside, dtype=np.int8)
    row_offset, column_offset = center - me.position[0], center - me.position[1]
    height, width = snapshot.owner.shape
    tilemap[row_offset:row_offset+height, column_offset:column_offset+width] = np.where(
        snapshot.owner == me.team, encoding.friendly, encoding.enemy)
    for index, agent in enumerate(ordered):
        if agent.alive:
            values = encoding.friendly_agents if index < 3 else encoding.enemy_agents
            row, column = agent.position
            tilemap[row+row_offset, column+column_offset] = values[index % 3]

    world_codes, decision_round, source = context
    codes = np.array([int(rotate_action(code, rotation)) if code else 0 for code in world_codes], dtype=np.int8)
    known = (codes != 0).astype(np.int8)
    features = np.zeros((3, 9), dtype=np.float32)
    for index in np.flatnonzero(known):
        features[index, int(codes[index])-1] = 1
    return {
        "tilemap": np.rot90(tilemap, -rotation).copy(),
        "team_actions": codes,
        "auxiliary": {
            "agent_teams": np.array([1, 1, 1, 0, 0, 0], dtype=np.int8),
            "agent_alive": np.array([a.alive for a in ordered], dtype=np.int8),
            "agent_attack_ready": np.array([a.alive and not snapshot.terminated and
                snapshot.tick + 1 - a.last_attack_tick >= 2 for a in ordered], dtype=np.int8),
            "agent_respawn_wait": np.array([0 if a.respawn_at is None else max(0, a.respawn_at-snapshot.tick)
                                            for a in ordered], dtype=np.int32),
            "self_index": int(aid.rsplit("_", 1)[1]), "self_team": 1,
            "tick": snapshot.tick, "max_ticks": snapshot.max_ticks,
            "remaining_ticks": max(0, snapshot.max_ticks-snapshot.tick),
            "areas": np.array([snapshot.areas[me.team], snapshot.areas[1-me.team]], dtype=np.int32),
            "decision_strategy": strategy, "decision_round": decision_round, "action_source": source,
            "team_actions_known": known, "team_action_features": features,
            "action_mask": rotate_action_mask(action_mask, rotation),
        },
    }
