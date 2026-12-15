"""受控动作比较。训练、选强度、最终比较各自使用独立牌墙域。"""
import json
import time

import torch
from torch.nn.utils.rnn import pad_sequence

from pdh_v2.branch.model import BranchActor, ValueHead, objective, net_score
from pdh_v2.table.infra_io import atomic_json, digest
from pdh_v2.table.model1_selection import choose_candidate, selection_rule
from pdh_v2.table.study_contract import StudyConfig
from pdh_v2.table.trajectory_checks import compare_evaluation
from pdh_v2.table.study_evaluation import (compare_conditions, diagnostic_control,
                                           evaluate_conditions)

STRENGTHS = (0., .1, .2)
SEEDS = (21031, 21037, 21041)


@torch.no_grad()
def encode(nodes, context, device, static=False):
    """仅取分支发生前已知信息。实体动作缺位按 mask 屏蔽。"""
    def matrix(key):
        """按批次投影公开观察。"""
        return torch.tensor([n[key] for n in nodes], device=device, dtype=torch.float32)
    actions = pad_sequence([torch.tensor(n['actions']) for n in nodes], batch_first=True).to(device)
    y = pad_sequence([torch.tensor(n['labels']) for n in nodes], batch_first=True).to(device)
    mask = actions[..., 0].bool()
    n, width = mask.shape
    owners = torch.arange(n, device=device).repeat_interleave(width)
    x = context(matrix('obs'), matrix('history'), actions.flatten(0, 1), owners,
                matrix('supply'), static)
    return x.reshape(n, width, -1), y, mask


def fit(data, seed, direct, directory, steps=600):
    """训练比较器，冻结策略与预测头。每臂完全同批次顺序。"""
    x, labels, mask = data
    torch.manual_seed(seed)
    model = ValueHead(direct).to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=.0003)
    rng = torch.Generator().manual_seed(seed)
    directory.mkdir()
    for step in range(steps+1):
        if step in (0, steps):
            file = directory/f'head-{step}.pt'
            torch.save(dict(state=model.state_dict(), direct=direct, step=step, seed=seed), file)
            atomic_json(file.with_suffix('.json'), dict(sha256=digest(file)))
        if step == steps:
            break
        ids = torch.randint(len(x), (256,), generator=rng).to(x.device)
        loss = objective(model, x[ids], labels[ids], mask[ids])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step % 25 == 0 or step+1 == steps:
            with (directory/'loss.jsonl').open('a') as fp:
                print(json.dumps(dict(step=step+1, loss=loss.item()), allow_nan=False), file=fp)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError('branch.nonfinite_model')
    return model.eval()


@torch.no_grad()
def validation(head, data):
    """按父手计算未见的首选与次选差值误差，同时报告恒零预测。"""
    x, labels, _ = data
    pred, _ = head(x)
    actual = net_score(labels)/32.
    truth = actual[:, 0]-actual[:, 1]
    diff = pred[:, 0]-pred[:, 1]
    return dict(n=len(x), mse=(diff-truth).square().mean().item(),
                zero_mse=truth.square().mean().item(), nonzero=int(truth.ne(0).sum()))


def screen(base, old, context, heads, config, seed, output, store, owner):
    """先锁强度，再打开比较墙。诊断模型必须与基线逐手一致。"""
    def evaluate(actor, label, selection=False):
        """记录独立墙域下的完整轨迹。"""
        domain = 'selection-development' if selection else 'development'
        size = config.selection_hands if selection else config.evaluation_hands
        t = time.monotonic()
        rows, summary = evaluate_conditions(actor, base, config, seed, output/domain/label,
                                            store, owner, label, domain=domain, hands=size)
        print(seed, domain, label, round(time.monotonic()-t, 2), flush=True)
        return rows

    def actor(name, strength):
        """构造同结构比较臂。"""
        return BranchActor(base, context, heads[name], strength, name == 'prior')

    initial = evaluate(base, 'baseline', True)
    selected = {}
    for name in heads:
        options = [dict(update=0)]
        for index, weight in enumerate(STRENGTHS[1:], 1):
            rows = evaluate(actor(name, weight), name+str(index), True)
            options.append(dict(update=index,
                                comparisons=compare_conditions(initial, rows, config)))
        chosen = choose_candidate(options, selection_rule())['update']
        selected[name] = dict(strength=STRENGTHS[chosen], options=options)
    atomic_json(output/'selection.json', selected)
    final = {'baseline': evaluate(base, 'baseline'),
             'diagnostic': evaluate(actor('dynamic', 0.), 'diagnostic')}
    for opponent in config.opponents:
        root = output/'development'
        if (not diagnostic_control(final['baseline'][opponent], final['diagnostic'][opponent])
                or not compare_evaluation(root/'baseline'/opponent, root/'diagnostic'/opponent,
                                          config.evaluation_hands)):
            raise ValueError('branch.diagnostic_mismatch')
    for name in heads:
        final[name] = evaluate(actor(name, selected[name]['strength']), name)
    final['both'] = evaluate(old, 'both')
    matched = BranchActor(base, context, heads['dynamic'], selected['dynamic']['strength'], True)
    final['swap'] = evaluate(matched, 'swap')
    comparisons = {name: compare_conditions(final[name], final['dynamic'], config)
                   for name in ('baseline', 'prior', 'direct', 'both', 'swap')}
    changed = sum(a['state_sha256'] != b['state_sha256'] for op in config.opponents
                  for a, b in zip(final['dynamic'][op], final['swap'][op], strict=True))
    result = dict(comparisons=comparisons, changed_trajectories=changed, promoted=False)
    atomic_json(output/'results.json', result)
    return result


def experiment(base, old, context, train, valid, store, owner, output, device):
    """每种子共用同一份父手集。验证折不拟合、不用于重新选择训练步数。"""
    splits = {prior: (encode(train, context, device, prior),
                      encode(valid, context, device, prior)) for prior in (False, True)}
    config = StudyConfig(seeds=SEEDS, device=device.type, backend='cpp', evaluation_hands=256,
                         evaluation_environments=64, selection_hands=128,
                         target_profile='rtx4080-super')
    atomic_json(output/'config.json', config.to_dict())
    results = []
    for seed in SEEDS:
        folder = output/f'seed-{seed}'
        folder.mkdir()
        heads, metrics = {}, {}
        for name in ('direct', 'prior', 'dynamic'):
            data, validation_data = splits[name == 'prior']
            head = fit(data, seed, name == 'direct', folder/name)
            metrics[name] = validation(head, validation_data)
            heads[name] = head
        atomic_json(folder/'validation.json', metrics)
        results.append(screen(base, old, context, heads, config, seed, folder,
                              store, f'{owner}:{seed}'))
    differences = [sum(v['comparison']['score']['delta'] for v in
                       r['comparisons']['prior'].values())/3 for r in results]
    regression = any(v['raw_development_gate'] == 'REGRESSION' for r in results
                     for arm in r['comparisons'].values() for v in arm.values())
    stop = regression or max(differences) <= 0 or not any(
        r['changed_trajectories'] for r in results)
    return dict(delta_vs_prior=differences, stop_expansion=stop, promoted=False,
                scientific_status='INCONCLUSIVE')
