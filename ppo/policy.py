from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Categorical
from torch.nn import functional as F

from .actor_critic import TeamPolicy
from territory_rl.config import GameConfig
from territory_rl.models import Action
from territory_rl.observation import raw_team_features, reflect_action


TEAM_SIZE = 3


class StateBatch(NamedTuple):
    board: Tensor
    features: Tensor


class RawStateBatch(NamedTuple):
    board: Tensor
    own: Tensor
    entities: Tensor
    reflected: Tensor
    slot: Tensor


def concatenate_states(states):
    return type(states[0])(*(torch.cat(column) for column in zip(*states, strict=True)))


def select_states(state, rows):
    return type(state)(*(tensor[rows] for tensor in state))


def current_states(matches):
    return [match.observations[agent] for match in matches for agent in match.learners]


def encode_states(observations):
    """Encode the policy-facing board and state in the requesting team's slot order."""
    owner = np.stack([obs["owner"] for obs in observations])
    batch_size, height, width = owner.shape
    board = np.zeros((batch_size, 8, height, width), dtype=np.float32)
    board[:, 0] = owner == 1
    board[:, 1] = owner == -1
    alive = np.stack([obs["agent_alive"] for obs in observations])
    ready = np.stack([obs["agent_attack_ready"] for obs in observations])
    wait = np.stack([obs["agent_respawn_wait"] for obs in observations]).astype(np.float32)
    positions = np.stack([obs["agent_positions"] for obs in observations])
    samples, slots = np.nonzero(alive)
    rows, columns = positions[samples, slots].T
    board[samples, slots + 2, rows, columns] = 1.0
    identity = np.eye(3, dtype=np.float32)[[obs["self_index"] for obs in observations]]
    time = np.array([obs["remaining_ticks"] / obs["max_ticks"] for obs in observations])
    features = np.column_stack((alive, ready, wait / (1 + wait), identity, time)).astype(np.float32)
    return StateBatch(torch.from_numpy(board), torch.from_numpy(features))


def encode_proposals(observations, hide_teammates=False):
    """Return slots and their visibility mask, with the self slot kept in the ablation."""
    features = torch.from_numpy(np.stack([obs["team_action_features"] for obs in observations]))
    known = np.stack([obs["team_actions_known"] for obs in observations]).astype(bool)
    if hide_teammates:
        own_slots = np.eye(3, dtype=bool)[[obs["self_index"] for obs in observations]]
        known &= own_slots
    known = torch.from_numpy(known)
    return features.masked_fill(~known.unsqueeze(-1), 0), known


def action_masks(observations):
    return torch.from_numpy(np.stack([obs["action_mask"] for obs in observations])).bool()


def pad_board(board, canvas_shape):
    height, width = board.shape[-2:]
    extra_rows = canvas_shape[0] - height
    extra_columns = canvas_shape[1] - width
    if extra_rows < 0 or extra_columns < 0:
        raise ValueError(f"map {(height, width)} exceeds the policy canvas {canvas_shape}")
    if extra_rows or extra_columns:
        top, left = extra_rows // 2, extra_columns // 2
        board = F.pad(board, (left, extra_columns - left, top, extra_rows - top))
    return board


class CommunicationPolicy(nn.Module):
    def __init__(self, height, width):
        super().__init__()
        self.canvas_shape = (height, width)
        self.board_encoder = nn.Sequential(
            nn.Conv2d(8, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.state_encoder = nn.Sequential(nn.Linear(16 * height * width + 22, 128), nn.Tanh())
        self.proposal_head = nn.Linear(128, 9)
        self.message_encoder = nn.Sequential(nn.Linear(9, 16), nn.Tanh())
        self.action_head = nn.Sequential(nn.Linear(128 + 3 * 16, 128), nn.Tanh(), nn.Linear(128, 9))
        self.value_head = nn.Linear(128, 1)
        for head in (self.proposal_head, self.action_head[-1]):
            nn.init.orthogonal_(head.weight, gain=0.01)
            nn.init.zeros_(head.bias)

    @staticmethod
    def state_batch(matches):
        return encode_states(current_states(matches))

    def encode(self, state):
        board = pad_board(state.board, self.canvas_shape)
        return self.state_encoder(torch.cat((self.board_encoder(board), state.features), dim=-1))

    def proposal(self, state, mask):
        return Categorical(logits=self.proposal_head(state).masked_fill(~mask, -torch.inf))

    def action(self, state, proposals, known, mask):
        messages = self.message_encoder(proposals) * known.unsqueeze(-1)
        logits = self.action_head(torch.cat((state, messages.flatten(start_dim=-2)), dim=-1))
        return Categorical(logits=logits.masked_fill(~mask, -torch.inf))

    def value(self, state):
        return self.value_head(state).squeeze(-1)


class RawLatent(NamedTuple):
    features: Tensor
    actor_input: Tensor
    reflected: Tensor
    slot: Tensor


class RawFeedbackPolicy(TeamPolicy):
    """Raw actor-critic with a teammate-proposal input to the actor."""

    def __init__(self, height, width):
        hidden = 128
        super().__init__(height * width, {"entity_hidden": 32, "hidden": hidden})
        self.canvas_shape = (height, width)
        self.register_buffer("reflected_actions", torch.tensor([reflect_action(a, 1).index for a in Action]),
                             persistent=False)
        # With all teammate inputs masked, the bias-free network adds exactly zero.
        self.feedback = nn.Sequential(
            nn.Linear(TEAM_SIZE * len(Action), 16, bias=False), nn.Tanh(), nn.Linear(16, hidden, bias=False),
        )

    @staticmethod
    def state_batch(matches):
        states = []
        for match in matches:
            snapshot = match.env.core.observe(match.team, 0)
            reflected = match.team == "blue"
            board, own, entities = raw_team_features(snapshot, int(reflected))
            states.append(RawStateBatch(
                torch.from_numpy(board.reshape(TEAM_SIZE, *snapshot.owner.shape)),
                torch.from_numpy(own), torch.from_numpy(entities),
                torch.full((TEAM_SIZE,), reflected, dtype=torch.bool), torch.arange(TEAM_SIZE),
            ))
        return concatenate_states(states)

    def encode(self, state):
        board = pad_board(state.board, self.canvas_shape).flatten(1)
        features = self.encode_features(board, state.own, state.entities)
        return RawLatent(features, self.actor[0](features), state.reflected, state.slot)

    def _reflect(self, actions, reflected):
        return torch.where(reflected.unsqueeze(-1), actions[..., self.reflected_actions], actions)

    def _distribution(self, actor_input, reflected, mask):
        logits = self.actor[-1](self.actor[1](actor_input))
        world_logits = self._reflect(logits, reflected)
        return Categorical(logits=world_logits.masked_fill(~mask, torch.finfo(logits.dtype).min))

    def proposal(self, state, mask):
        return self._distribution(state.actor_input, state.reflected, mask)

    def action(self, state, proposals, known, mask):
        slots = torch.arange(TEAM_SIZE, device=known.device)
        peers = known & (slots != state.slot.unsqueeze(-1))
        messages = self._reflect(proposals, state.reflected.unsqueeze(-1)).masked_fill(~peers.unsqueeze(-1), 0)
        actor_input = state.actor_input + self.feedback(messages.flatten(1))
        return self._distribution(actor_input, state.reflected, mask)

    def value(self, state):
        return self.critic(state.features).squeeze(-1)


POLICY_TYPES = {"cnn": CommunicationPolicy, "raw": RawFeedbackPolicy}


def checkpoint_architecture(checkpoint):
    architecture = checkpoint.get("training", {}).get("architecture", "cnn")
    return "raw" if architecture == "sl-rl-raw" else architecture


def policy_from_checkpoint(checkpoint):
    game = checkpoint["game"]
    canvas = checkpoint.get("canvas_shape", (game["height"], game["width"]))
    policy = POLICY_TYPES[checkpoint_architecture(checkpoint)](*canvas)
    policy.load_state_dict(checkpoint["model"])
    return policy.eval()


def game_config_from_metadata(metadata):
    """Load settings from current and legacy PPO checkpoint or evaluation metadata."""
    fields = dict(metadata)
    # Older checkpoints recorded the environment name as a game setting.
    fields.pop("rules_version", None)
    return GameConfig(**fields)
