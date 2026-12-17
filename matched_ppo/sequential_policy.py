"""앞선 아군의 확정 행동을 읽는 팀 정책입니다."""

import torch

from .arena import PEER_FEATURES, TEAM_SIZE, reflect
from .policy import VanillaPolicy
from territory_rl.models import Action

SENDER_WIDTH = len(Action) + PEER_FEATURES
CONTEXT_WIDTH = TEAM_SIZE + TEAM_SIZE * SENDER_WIDTH


class SequentialPolicy(VanillaPolicy):
    strategy = "sequential"

    def __init__(self, config):
        super().__init__(config, actor_context=CONTEXT_WIDTH)

    def collect_actions(self, matches, inputs, *, greedy=False, hide_actions=False):
        board, own, peers, mask = inputs
        encoded = self.encode(board.flatten(0, 1), own.flatten(0, 1),
                              peers.flatten(0, 1)).reshape(len(matches), TEAM_SIZE, -1)
        values = self.critic(encoded).squeeze(-1)
        contexts, actions, log_probabilities = [], [], []
        for index in range(TEAM_SIZE):
            context = own.new_zeros(len(matches), CONTEXT_WIDTH)
            context[:, index] = 1
            messages = context[:, TEAM_SIZE:].reshape(len(matches), TEAM_SIZE, SENDER_WIDTH)
            for row, match in enumerate(matches):
                state = match.env.observe(match.team, index)
                peer_ids = [agent.agent_id for agent in state.agents
                            if agent.agent_id != match.learners[index]]
                for sender, code in enumerate(match.committed(index)):
                    if code:
                        world = match.env.action_to_world(Action(int(code)))
                        if not hide_actions:
                            messages[row, sender, reflect(world, match.side).index] = 1
                        peer = peer_ids.index(match.learners[sender])
                        messages[row, sender, len(Action):] = peers[row, index, peer]
            dist = self.distribution(encoded[:, index], mask[:, index], context)
            chosen = dist.probs.argmax(dim=1) if greedy else dist.sample()
            for match, action in zip(matches, chosen.tolist(), strict=True):
                match.publish(index, action)
            contexts.append(context)
            actions.append(chosen)
            log_probabilities.append(dist.log_prob(chosen))
        return (torch.stack(contexts, dim=1), torch.stack(actions, dim=1),
                torch.stack(log_probabilities, dim=1), values)


    def action_information_effect(self, inputs, context):
        """공개 때와 같은 상태·송신자 속성에서 행동 코드만 가린 차이를 측정합니다."""
        board, own, peers, mask = (data.flatten(0, 1) for data in inputs)
        public = context.flatten(0, 1)
        hidden = public.clone()
        hidden[:, TEAM_SIZE:].reshape(-1, TEAM_SIZE, SENDER_WIDTH)[:, :, :len(Action)] = 0
        encoded = self.encode(board, own, peers)
        open_probs = self.distribution(encoded, mask, public).probs
        hidden_probs = self.distribution(encoded, mask, hidden).probs
        eligible = (mask.sum(1) > 1) & (public[:, 0] == 0)
        distance = (open_probs - hidden_probs).abs().sum(1) * .5
        changed = open_probs.argmax(1) != hidden_probs.argmax(1)
        return {"eligible": int(eligible.sum()), "changed": int((changed & eligible).sum()),
                "sum_tv": float(distance[eligible].sum())}
