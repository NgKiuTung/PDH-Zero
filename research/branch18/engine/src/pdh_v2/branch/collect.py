"""从已登记的自然手分叉。分支只产生 TRAIN 标签，绝不用于在线选牌。"""
from copy import deepcopy
import json
import random
from pathlib import Path

import torch

from pdh_v2.branch.public import supply
from pdh_v2.game.actions import ActionKind
from pdh_v2.rollout import BatchedSessions
from pdh_v2.table.data import infer
from pdh_v2.table.study_contract import derived_seed
from pdh_v2.training.events import ReplayWriter
from pdh_v2.training.loss_attribution import payment_attribution
from pdh_v2.training.responsibility_metrics import responsibility_row


def choices(view, logits, seed):
    """按原策略排名，合并实体副本，跳过可胡或首选非弃牌。"""
    if any(a.kind is ActionKind.WIN for a in view.actions):
        return []
    order = logits.argsort(descending=True, stable=True).tolist()
    if view.actions[order[0]].kind is not ActionKind.DISCARD:
        return []
    unique = {}
    for i in order:
        action = view.actions[i]
        if action.kind is ActionKind.DISCARD:
            unique.setdefault(action.tiles[0] // 4, i)
    ranked = list(unique.values())
    if len(ranked) > 2:
        return ranked[:2] + [random.Random(seed).choice(ranked[2:])]
    return ranked


def settlement(terminal, seat):
    """逐笔校验本金与中马增量，保持真实净分尺度。"""
    detail = payment_attribution(terminal, seat)
    score = terminal.receipt[seat]
    row = responsibility_row(dict(candidate_seat=seat, score=score, **detail))
    labels = [row[k] for k in ('total_income', 'direct_loss', 'ordinary_self_draw_share')]
    if sum(terminal.receipt) or score != labels[0]-labels[1]-labels[2]:
        raise ValueError('branch.ledger_mismatch')
    return labels


def play(actor, table, states, device, seat, phase=None, forced=None):
    """每座位独立记忆。分叉快照已消费本次观察，强制首步不能再推进 GRU。"""
    fork = None
    for step in range(2048):
        view = table.requests()[0].view
        player = view.player
        if forced is not None:
            index, forced = forced, None
        else:
            logits, states[player] = infer(actor, view, states[player], device)
            index = int(logits.argmax())
            hand = table.sessions[0].current_hand
            left = hand.wall.remaining
            band = 0 if left > 54 else 1 if left >= 28 else 2
            if fork is None and seat == player and phase in (band, -1):
                ids = choices(view, logits, derived_seed(table.sessions[0].seed, 'third'))
                if len(ids) >= 2:
                    fork = (deepcopy(table), [s.clone() for s in states], ids,
                            dict(step=step, seat=seat, band=band, left=left,
                                 obs=list(map(float, view.observation)),
                                 history=states[seat].flatten().cpu().tolist(),
                                 supply=supply(hand.players, seat),
                                 actions=[list(map(float, view.action_features[i]))
                                          for i in ids]))
        result = table.step({0: index}, drain=True)
        if result:
            return result[0], fork
    raise RuntimeError('branch.unfinished_hand')


def verify_reference(parent, replay):
    """先验证完整原路径，包含结算和下一把预发事件。"""
    if (parent.transcript.to_json() != replay.transcript.to_json()
            or parent.receipt != replay.receipt or parent.audit != replay.audit):
        raise ValueError('branch.reference_drift')


@torch.no_grad()
def collect_one(actor, seed, seat, phase, store, owner, folder: Path, device):
    """一父手一行。未命中也保留其完整自然轨迹和分母。"""
    store.reserve_initial([seed], owner, 'train')
    table = BatchedSessions(1, seed)
    states = [actor.initial_state(1, device) for _ in range(4)]
    parent, fork = play(actor, table, states, device, seat, phase)
    terminals = [parent]
    row = dict(seed=seed, seat=seat, phase=phase, node=None)
    if fork is not None:
        snapshot, hidden, ids, node = fork
        for rank, action in enumerate(ids):
            terminal, _ = play(actor, deepcopy(snapshot), list(hidden), device, seat,
                               forced=action)
            if rank == 0:
                verify_reference(parent, terminal)
            else:
                terminals.append(terminal)
        row['node'] = node
        node['indices'] = ids
        node['labels'] = [settlement(t, seat) for t in terminals]
    for rank, terminal in enumerate(terminals):
        store.terminal_callback(owner, 'train', f'{owner}:branch-{rank}')(terminal)
    row['digests'] = [t.transcript.state_sha256 for t in terminals]
    ReplayWriter(folder/'hands.jsonl.gz').write_many(tuple(terminals), update=seed)
    with (folder/'parents.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False)+'\n')
    return row
