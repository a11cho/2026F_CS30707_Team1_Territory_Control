"""팀원 셋이 공유하는 raw Actor-Critic과 배치 샘플링입니다."""

import torch
from torch import nn
from torch.distributions import Categorical

from .arena import OWN_FEATURES, PEER_FEATURES, TEAM_SIZE
from territory_rl.models import Action


class VanillaPolicy(nn.Module):
    strategy = "independent"

    def __init__(self, config, actor_context=0):
        super().__init__()
        game = config["game"]
        model = config["model"]
        width = game["height"] * game["width"] + OWN_FEATURES + model["entity_hidden"] + 1
        hidden = model["hidden"]
        self.entity = nn.Sequential(nn.Linear(PEER_FEATURES, model["entity_hidden"]), nn.Tanh())
        self.actor = nn.Sequential(nn.Linear(width + actor_context, hidden), nn.Tanh(),
                                   nn.Linear(hidden, len(Action)))
        self.critic = nn.Sequential(nn.Linear(width, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def encode(self, board, own, peers):
        count = own.new_full((len(own), 1), peers.shape[1])
        return torch.cat((board, own, self.entity(peers).mean(1), count), dim=1)

    def distribution(self, encoded, mask, context):
        logits = self.actor(torch.cat((encoded, context), dim=1))
        return Categorical(logits=logits.masked_fill(~mask, torch.finfo(logits.dtype).min))

    def value(self, board, own, peers):
        return self.critic(self.encode(board, own, peers)).squeeze(-1)

    def forward(self, board, own, peers, mask, context):
        encoded = self.encode(board, own, peers)
        return self.distribution(encoded, mask, context), self.critic(encoded).squeeze(-1)

    def collect_actions(self, matches, inputs, *, greedy=False):
        board, own, peers, mask = (data.flatten(0, 1) for data in inputs)
        context = own.new_empty(len(own), 0)
        dist, values = self(board, own, peers, mask, context)
        actions = dist.probs.argmax(dim=1) if greedy else dist.sample()
        for match, team_actions in zip(matches, actions.reshape(-1, TEAM_SIZE).tolist(), strict=True):
            for index, action in enumerate(team_actions):
                match.publish(index, action)
        return (context.reshape(len(matches), TEAM_SIZE, 0), actions.reshape(-1, TEAM_SIZE),
                dist.log_prob(actions).reshape(-1, TEAM_SIZE), values.reshape(-1, TEAM_SIZE))

