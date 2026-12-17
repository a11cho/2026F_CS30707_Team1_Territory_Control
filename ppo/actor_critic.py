"""Shared actor-critic for raw and encoded territory maps."""

import torch
from torch import nn
from torch.distributions import Categorical

from territory_rl.models import Action


class TeamPolicy(nn.Module):
    def __init__(self, latent, config):
        super().__init__()
        entity_width, hidden = config["entity_hidden"], config["hidden"]
        self.entity = nn.Sequential(nn.Linear(6, entity_width), nn.Tanh())
        width = latent + 6 + entity_width + 1
        layers = config.get("hidden_layers", [hidden])
        if not layers or any(type(units) is not int or units < 1 for units in layers):
            raise ValueError("은닉층 폭은 양의 정수로 지정하세요.")

        def head(outputs):
            modules = []
            previous = width
            for units in layers:
                modules.extend([nn.Linear(previous, units), nn.Tanh()])
                previous = units
            modules.append(nn.Linear(previous, outputs))
            return nn.Sequential(*modules)

        self.actor = head(len(Action))
        self.critic = head(1)

    def encode_features(self, latent, own, entities):
        counts = own.new_full((len(own), 1), entities.shape[1])
        return torch.cat([latent, own, self.entity(entities).mean(1), counts], dim=1)

    def forward(self, latent, own, entities, mask):
        features = self.encode_features(latent, own, entities)
        logits = self.actor(features).masked_fill(~mask, torch.finfo(latent.dtype).min)
        return Categorical(logits=logits), self.critic(features).squeeze(-1)
