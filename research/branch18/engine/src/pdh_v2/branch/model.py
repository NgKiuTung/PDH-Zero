"""公开信息候选价值网络。正常决策不接收任何牌墙、结算或模拟对象。"""
from pathlib import Path

import torch
from torch import nn

from pdh_v2.branch import tile
from pdh_v2.game.actions import ActionKind
from pdh_v2.observation.encoder import ACTION_KIND_INDEX
from pdh_v2.training.candidate_store import file_digest

TILE_HASH = '165397b10372c6c49178bea2542c130c87d7efc4e5d99ecbfaa1ab9d6a7a0189'
WIDTH = 622 + 384 + 74 + 12 + 3 * (9 + 2 + 64)
DISCARD = ACTION_KIND_INDEX[ActionKind.DISCARD]
WIN = ACTION_KIND_INDEX[ActionKind.WIN]


class Context(nn.Module):
    """冻结已通过资格检查的两类预测，动态、先验两臂保留相同输入维度。"""

    def __init__(self, belief):
        super().__init__()
        path = Path(__file__).with_name('tile.pt')
        if file_digest(path) != TILE_HASH:
            raise ValueError('branch.tile_identity')
        saved = torch.load(path, weights_only=True, map_location='cpu')
        self.belief = belief
        self.tile = tile.make()
        self.tile.load_state_dict(saved['model'])
        self.register_buffer('gate', saved['gate'])
        self.register_buffer('prior', saved['prior'][:, 9:77].reshape(3, 2, 34))
        self.requires_grad_(False)

    @torch.no_grad()
    def forward(self, obs, history, features, owners, public_supply, static=False):
        """按座位保留路线与听牌状态、弃牌风险和路线变化交互。"""
        routes = self.belief.prior[None, :, :9].expand(len(obs), -1, -1)
        p = self.prior.unsqueeze(0).expand(len(obs), -1, -1, -1)
        if not static:
            routes = self.belief.forecast(obs, history)[..., :9]
            raw = self.tile(tile.features(obs)).sigmoid().transpose(-1, -2)
            p = torch.where(self.gate[..., None], raw, p)
        cards = features[:, 7:41]
        cards = cards / cards.sum(-1, keepdim=True).clamp_min(1e-9)
        risk = (p[owners] * cards[:, None, None, :]).sum(-1)
        delta = features[:, 54:62]
        cross = routes[owners, :, :8, None] * delta[:, None, None, :]
        return torch.cat((obs[owners], history[owners], features, public_supply[owners],
                          routes[owners].flatten(1), risk.flatten(1), cross.flatten(1)), 1)


class ValueHead(nn.Module):
    """直接净分与分解模式使用相同结构。分解模式输出收入、自责分和普通分担。"""

    def __init__(self, direct=False):
        super().__init__()
        self.direct = direct
        self.net = nn.Sequential(nn.Linear(WIDTH, 192), nn.SiLU(), nn.Linear(192, 96),
                                 nn.SiLU(), nn.Linear(96, 3))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        """计算候选表示或净收益。"""
        raw = self.net(x)
        if self.direct:
            return raw[..., 0], raw
        parts = torch.nn.functional.softplus(raw)
        return net_score(parts), parts


def net_score(parts):
    """收入减去两类互斥付款。标签仅在进入损失前除一次 32。"""
    return parts[..., 0] - parts[..., 1] - parts[..., 2]


def objective(head, x, labels, mask):
    """每父手等权；仅计真实候选的无序对，平方差对交换次序不变。"""
    target = labels / 32.
    pred, components = head(x)
    error = pred - net_score(target)
    valid = (mask[:, :, None] & mask[:, None, :]).triu(1)
    if not valid.any((1, 2)).all():
        raise ValueError('branch.insufficient_actions')
    loss = (error[:, :, None] - error[:, None, :]).square()
    main = ((loss * valid).sum((1, 2)) / valid.sum((1, 2))).mean()
    if head.direct:
        return main
    part = (components - target).square().mean(-1)
    return main + .25 * ((part * mask).sum(1) / mask.sum(1)).mean()


def rerank(logits, q, features, owners, strength, count):
    """仅在前两种弃牌间翻转。只抬高第二种，避免把第三种或碰杠挤到首位。"""
    if strength == 0:
        return logits
    if not torch.isfinite(q).all():
        raise FloatingPointError('branch.invalid_q')
    # 一次回传全部索引数据，避免逐桌 GPU 同步。
    data = torch.stack((owners, features[:, DISCARD], features[:, WIN],
                        features[:, 7:41].argmax(1), logits, q), 1).detach().cpu().tolist()
    groups = [[] for _ in range(count)]
    for i, row in enumerate(data):
        groups[int(row[0])].append(i)
    shifts = [0.] * len(data)
    for group in groups:
        if not group or any(data[i][2] for i in group):
            continue
        first = max(group, key=lambda i: data[i][4])
        if not data[first][1]:
            continue
        other = [i for i in group if data[i][1] and data[i][3] != data[first][3]]
        if other:
            second = max(other, key=lambda i: data[i][4])
            shifts[second] = min(.35, max(0., strength*(data[second][5]-data[first][5])))
    return logits + logits.new_tensor(shifts)


class BranchActor(nn.Module):
    """基线状态逐步更新一次，比较器不写入 GRU。"""

    requires_public_supply = True

    def __init__(self, base, context, head, strength, static=False):
        super().__init__()
        self.base, self.context, self.head = base, context, head
        self.strength, self.static = strength, static

    def initial_state(self, count, device):
        """一手一座位一状态。"""
        return self.base.initial_state(count, device)

    def forward_step(self, obs, hidden, features, owners, *, public_supply):
        """只接收合法公开特征。"""
        logits, risk, value, state = self.base.forward_step(obs, hidden, features, owners)
        x = self.context(obs, state, features, owners, public_supply, self.static)
        q, _ = self.head(x)
        return rerank(logits, q, features, owners, self.strength, len(obs)), risk, value, state
