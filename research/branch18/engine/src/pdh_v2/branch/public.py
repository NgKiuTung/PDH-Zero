"""只投影已经落地的公开供牌事实。禁止读取手牌、审计链和未来牌墙。"""
from pdh_v2.tiles import MeldKind


def supply(players, seat):
    """按下家、对家、上家分别保留碰起源数、明杠数、本人供牌数和第四碰责任。"""
    result = []
    for offset in (1, 2, 3):
        groups = players[(seat + offset) % 4].melds
        pong = [g for g in groups if g.meld.kind in (MeldKind.PONG, MeldKind.ADDED_KONG)]
        result.extend((len(pong)/4, sum(g.meld.kind is MeldKind.OPEN_KONG for g in groups)/4,
                       sum(g.provider == seat for g in groups)/4,
                       float(len(pong) == 4 and pong[-1].provider == seat)))
    return tuple(result)
