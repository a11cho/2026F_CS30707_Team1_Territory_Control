"""64틱 롤아웃에서 실제 종료를 구분해 GAE와 PPO 갱신을 계산합니다."""

from typing import NamedTuple
import torch


class Transition(NamedTuple):
    board: torch.Tensor
    own: torch.Tensor
    peers: torch.Tensor
    mask: torch.Tensor
    context: torch.Tensor
    action: torch.Tensor
    old_log_prob: torch.Tensor
    value: torch.Tensor
    reward: torch.Tensor
    terminated: bool


def trajectory(records, bootstrap, opt):
    """같은 환경 슬롯의 연속 틱을 처리하고, 에피소드 경계에서 GAE를 끊습니다."""
    board, own, peers, mask, context, action, old_log_prob, values, rewards, ends = zip(*records)
    following_value = bootstrap
    running = torch.zeros_like(bootstrap)
    advantages = []
    for value, reward, done in zip(reversed(values), reversed(rewards), reversed(ends), strict=True):
        continuation = 0.0 if done else 1.0
        delta = reward + opt["gamma"] * following_value * continuation - value
        running = delta + opt["gamma"] * opt["gae_lambda"] * continuation * running
        advantages.append(running)
        following_value = value
    advantage = torch.stack(advantages[::-1])
    targets = advantage + torch.stack(values)
    columns = [torch.stack(column) for column in (board, own, peers, mask, context, action, old_log_prob)]
    return tuple(column.flatten(0, 1) for column in (*columns, advantage, targets))


def update(policy, optimizer, rollouts, opt):
    board, own, peers, mask, context, actions, old, adv, targets = (
        torch.cat(items) for items in zip(*rollouts, strict=True)
    )
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    totals = torch.zeros(4, dtype=torch.float64)
    for _ in range(opt["epochs"]):
        for indices in torch.randperm(len(adv)).split(opt["minibatch_size"]):
            dist, value = policy(board[indices], own[indices], peers[indices], mask[indices], context[indices])
            log_ratio = dist.log_prob(actions[indices]) - old[indices]
            ratio = log_ratio.exp()
            weight = adv[indices]
            clipped = ratio.clamp(1 - opt["clip"], 1 + opt["clip"])
            actor = -torch.minimum(ratio * weight, clipped * weight).mean()
            critic = (value - targets[indices]).square().mean()
            entropy = dist.entropy().mean()
            loss = actor + opt["value_coef"] * critic - opt["entropy_coef"] * entropy
            if not torch.isfinite(loss):
                raise FloatingPointError("PPO 손실이 유한하지 않습니다.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), opt["max_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                approx_kl = ((ratio - 1) - log_ratio).mean()
                totals += torch.stack((actor, critic, entropy, approx_kl)) * len(indices)
    metrics = (totals / (opt["epochs"] * len(adv))).tolist()
    return dict(zip(("actor_loss", "critic_loss", "entropy", "approx_kl"), metrics, strict=True))

