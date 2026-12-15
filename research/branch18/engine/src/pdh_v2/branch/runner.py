"""阶段隔离。check 使用临时合成测试局，pilot 不优化，study 只接受已通过的 pilot。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import multiprocessing
import sqlite3
import tempfile
import time

import torch

from pdh_v2 import __version__, native
from pdh_v2.branch.collect import collect_one
from pdh_v2.branch.model import Context, TILE_HASH
from pdh_v2.branch.study import encode, experiment, SEEDS
from pdh_v2.table.checkpoints import load_candidate
from pdh_v2.table.data import contract, load_baseline, records
from pdh_v2.replay.audit import audit_terminal_record
from pdh_v2.table.exposure import ExposureStore
from pdh_v2.table.infra_io import atomic_json, digest, read_json, source_members
from pdh_v2.table.study_contract import derived_seed

ROOT = Path(__file__).resolve().parents[3]
BASE = ('evidence/v2-refinement-rc4.1/REFINE_20261003T131918636050Z/'
        'checkpoints/candidates/d000000266137/model.pt')
OLD = ('evidence/v2-rc5-model1/GPUCHECK_20261214_response1/run/study/'
       'seed-66871997351946/joint/candidates/update-0002-proposal.pt')
OLD_HASH = 'd6834b6fcf2473fe4368556676449fd6ecb84ae5474ec43e0a01110d4ebe8964'
REGISTRY = 'evidence/v2-refinement-rc5/.wall-exposures.sqlite3'


def identity(project):
    """固定工程身份，禁止新建空牌墙登记库。"""
    source_members(ROOT)
    db = project/REGISTRY
    if not db.is_file() or digest(project/OLD) != OLD_HASH:
        raise ValueError('branch.inputs_missing_or_changed')
    with sqlite3.connect(db.as_uri()+'?mode=ro', uri=True) as conn:
        known = set(conn.execute('SELECT digest,role FROM rc5_sources'))
        if not all((d, role) in known for role, ds in
                   contract()['historical_replay_sha256'].items() for d in ds):
            raise ValueError('branch.missing_history')
    return dict(version=__version__, manifest=digest(ROOT/'FILES.sha256'), tile=TILE_HASH,
                baseline=contract()['baseline']['sha256'], old=OLD_HASH)


def inputs(project, device):
    """加载受哈希约束的冻结模型。"""
    base = load_baseline(project/BASE, device).requires_grad_(False)
    old, _ = load_candidate(project/OLD, device)
    context = Context(old.belief).to(device)
    return base, old, context


def worker(project, output, stage, shard, workers, count):
    """各分片使用独立父手。仅 CPU 推进规则，禁止将临时试局加入生产登记库。"""
    native.configure('cpp')
    torch.set_num_threads(1)
    base = load_baseline(project/BASE, torch.device('cpu')).requires_grad_(False)
    folder = output/f'shard-{shard}'
    folder.mkdir()
    start = time.monotonic()
    hits = 0
    branches = 0
    with ExposureStore(project/REGISTRY) as store:
        store.require_known_history()
        for offset, i in enumerate(range(shard, count, workers), 1):
            if (output/'STOP').exists() or time.monotonic()-start > 14400:
                raise TimeoutError('branch.collection_stopped')
            seed = derived_seed(i, __version__+'-'+stage)
            row = collect_one(base, seed, i%4, -1 if stage=='pilot' else i%3,
                              store, output.name, folder, torch.device('cpu'))
            hits += int(row['node'] is not None)
            branches += len(row['digests'])-1
            if offset % 8 == 0 or i+workers >= count:
                atomic_json(folder/'status.json', dict(pid=os.getpid(), parents=offset, hits=hits,
                            alternatives=branches, seconds=time.monotonic()-start))
    return read_json(folder/'status.json')


def checked_rows(path):
    """逐父手绑定完整轨迹、同墙前缀和结算。失败时不进入训练。"""
    stream = records(path.with_name('hands.jsonl.gz'))
    with path.open(encoding='utf8') as fp:
        for line in fp:
            row = json.loads(line)
            node, ref = row['node'], None
            indices = set()
            for rank, key in enumerate(row['digests']):
                rec = next(stream, None)
                if rec is None or rec['audit']['session_seed'] != row['seed']:
                    raise ValueError('branch.broken_binding')
                tr = rec['transcript']
                if tr['state_sha256'] != key:
                    raise ValueError('branch.broken_digest')
                audit_terminal_record(rec)
                if node:
                    i = node['step']
                    point = (tr['wall'], tr['actions'][:i])
                    action = tr['actions'][i]
                    kind = action['tiles'][0] // 4
                    if (action['kind'] != 'DISCARD' or action['player'] != row['seat']
                            or kind in indices or (ref is not None and ref != point)
                            or not node['actions'][rank][7+kind]):
                        raise ValueError('branch.invalid_fork')
                    indices.add(kind)
                    ref = point
                    income, direct, share = node['labels'][rank]
                    if income-direct-share != rec['receipt'][row['seat']]:
                        raise ValueError('branch.wrong_return')
            yield row
    if next(stream, None) is not None:
        raise ValueError('branch.orphan_record')


def gather(output, count, stage):
    """整父手分折。任何重复、缺失、标签非有限或训练验证重叠都拒绝。"""
    train, valid, seen = [], [], set()
    for path in sorted(output.glob('shard-*/parents.jsonl')):
        for row in checked_rows(path):
            seed = row['seed']
            if seed in seen:
                raise ValueError('branch.duplicate_parent')
            seen.add(seed)
            node = row['node']
            if node:
                if len(node['history']) != 384 or len(node['labels']) != len(row['digests']):
                    raise ValueError('branch.invalid_sample')
                if not torch.isfinite(torch.tensor(node['labels'])).all():
                    raise ValueError('branch.invalid_label')
                (valid if derived_seed(seed,'branch-valid')%5 == 0 else train).append(node)
    if seen != {derived_seed(i, __version__+'-'+stage) for i in range(count)}:
        raise ValueError('branch.incomplete_parents')
    return sorted(train, key=lambda n:n['obs']), sorted(valid, key=lambda n:n['obs'])


def run(args):
    """按指定阶段运行，不自动衔接下一阶段。"""
    project = args.project.resolve()
    torch.set_num_threads(1)
    device = torch.device('cuda' if args.stage == 'study' else 'cpu')
    info = identity(project)
    if args.stage == 'study':
        if not torch.cuda.is_available() or args.pilot is None:
            raise ValueError('branch.study_requires_gpu_and_pilot')
        pilot = read_json(args.pilot/'result.json')
        expected = project/'evidence/v2-rc5-branch'/(__version__+'-pilot')
        if (args.pilot.resolve() != expected or pilot['stage'] != 'pilot'
                or pilot['identity'] != info
                or pilot['status'] != 'PASS' or pilot['parents'] != 128):
            raise ValueError('branch.invalid_pilot')
    base, old, context = inputs(project, device)
    if args.stage == 'check':
        # 测试使用独立、固定的夹具种子和临时数据库，生产历史库只读。
        with tempfile.TemporaryDirectory() as temp:
            with ExposureStore(Path(temp)/'probe.sqlite') as store:
                row = collect_one(base, 333, 0, -1, store, 'fixture', Path(temp), device)
                verified = list(checked_rows(Path(temp)/'parents.jsonl'))
                if verified != [json.loads(json.dumps(row))]:
                    raise ValueError('branch.roundtrip_mismatch')
                x, _, mask = encode([row['node']], context, device)
                if not torch.isfinite(x).all() or mask.sum()<2:
                    raise ValueError('branch.invalid_probe')
        print(json.dumps(dict(status='PASS', identity=info, stage='check', trained=False)))
        return
    count = 128 if args.stage == 'pilot' else 4096
    output = project/'evidence/v2-rc5-branch'/(__version__+'-'+args.stage)
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    plan = dict(stage=args.stage, parents=count, identity=info, workers=args.workers,
                seeds=SEEDS, pid=os.getpid(), device=str(device))
    atomic_json(output/'plan.json', plan)
    ctx = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(args.workers, mp_context=ctx) as pool:
        tasks = [pool.submit(worker, project, output, args.stage, i, args.workers, count)
                 for i in range(args.workers)]
        shards = [task.result() for task in tasks]
    train, valid = gather(output, count, args.stage)
    seconds = time.monotonic()-start
    plan.update(shards=shards, fit_nodes=len(train), valid_nodes=len(valid),
                collection_seconds=seconds, parents_per_second=count/seconds)
    atomic_json(output/'collection.json', plan)
    if not train or not valid:
        raise ValueError('branch.no_split')
    if args.stage == 'study':
        native.configure('cpp')
        with ExposureStore(project/REGISTRY) as store:
            store.require_known_history()
            plan.update(experiment(base,old,context,train,valid,store,output.name,output,device))
    if identity(project) != info:
        raise ValueError('branch.source_changed')
    plan.update(status='PASS', seconds=time.monotonic()-start)
    atomic_json(output/'result.json', plan)
    print(json.dumps(plan))


def main():
    """解析显式入口。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('check','pilot','study'))
    parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('--pilot', type=Path)
    parser.add_argument('--workers', type=int, default=3, choices=(1,2,3))
    run(parser.parse_args())


if __name__ == '__main__':
    main()
