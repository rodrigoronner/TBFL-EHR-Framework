"""
Grade de experimentos da revisão R1 (PPNA), com o protocolo novo:
  partição e splits por paciente, peso FedAvg pelo n_k bruto, 10% de validação por cliente
  (parada antecipada e recalibração), contrato FLRegistryRound, cinco seeds em tudo.

Os jobs estão em ordem de prioridade: P1 (necessários para a resposta) antes de P2.
A grade é retomável: um job cujo *_meta.json já existe em results_r1/ é pulado.

  python run_r1.py --list            # mostra os jobs e a contagem por bloco
  python run_r1.py                   # executa (TBFL_WORKERS=10, TBFL_CACHE=~/tbfl_work/cache)
  python run_r1.py --only P1         # só os blocos P1

Requer um nó Hardhat com pelo menos 400 contas em 127.0.0.1:8545 (hardhat.config.js).
"""
import argparse
import itertools
import os
import queue
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
OUT = os.environ.get('TBFL_OUT', os.path.join(HERE, '..', 'results_r1'))
CACHE = os.environ.get('TBFL_CACHE', os.path.join(HERE, '..', 'data', 'cache'))
CSV = os.path.join(HERE, '..', 'data', 'mortalidade_features.csv')
SEEDS = range(5)
R50 = ['--rounds', '50']
SLOT, N_ACCOUNTS = 30, 400            # contas por execução com cadeia (1 + 10 + até 15 Sybils)

ROBUST = ['median', 'trimmed', 'krum']
CONTENT = ['fedavg'] + ROBUST + ['normclip', 'foolsgold']


def blocks():
    b = []   # (prioridade, bloco, args)
    add = lambda p, name, args: b.append((p, name, args))
    for s in SEEDS:
        # Exp. 1: modelo limpo, 100 rodadas, avaliação por cliente (Fig. 6)
        add('P1', 'clean_main', ['--agg', 'tbfl', '--sybils', '0', '--rounds', '100',
                                 '--per_client', '--seed', str(s)])
        # Referências sem ataque para cada regra de agregação
        for agg in CONTENT:
            add('P1', 'clean_ref', ['--agg', agg, '--sybils', '0', '--seed', str(s)] + R50)
        # Exp. 2: Sybils idênticos
        for S, agg in itertools.product([2, 5, 10, 15], CONTENT + ['tbfl']):
            add('P1', 'identical', ['--agg', agg, '--sybils', str(S), '--seed', str(s)] + R50)
        # Exp. 3: Sybils adaptativos (sigma = 1)
        for S, agg in itertools.product([5, 10], ROBUST + ['foolsgold']):
            add('P1', 'adaptive', ['--agg', agg, '--sybils', str(S), '--sybil_diversity', '1',
                                   '--seed', str(s)] + R50)
        add('P1', 'adaptive', ['--agg', 'tbfl', '--sybils', '15', '--sybil_diversity', '1',
                               '--seed', str(s)] + R50)
        # Exp. 4: Sybils com rótulos invertidos
        for S, agg in itertools.product([5, 10], CONTENT + ['tbfl']):
            add('P1', 'labelflip', ['--agg', agg, '--sybils', str(S), '--sybil_mode', 'labelflip',
                                    '--seed', str(s)] + R50)
        add('P1', 'labelflip', ['--agg', 'tbfl', '--sybils', '15', '--sybil_mode', 'labelflip',
                                '--seed', str(s)] + R50)
        # D2: peso declarado = tamanho real de treino do Sybil (5000), independente da corrupção
        for S, agg in itertools.product([5, 10], ['fedavg', 'normclip']):
            add('P1', 'labelflip_decl', ['--agg', agg, '--sybils', str(S), '--sybil_mode',
                                         'labelflip', '--declared_size', '5000',
                                         '--seed', str(s)] + R50)
        # Exp. 5: insiders credenciados (rótulos invertidos), os maiores hospitais
        for k, rule in itertools.product([1, 2], ['fedavg', 'median']):
            add('P1', 'insider', ['--agg', 'tbfl', '--rule', rule, '--insiders', str(k),
                                  '--seed', str(s)] + R50)
        # D1/R1: parcela de peso do insider controlada (hospital de tamanho mediano)
        for w, rule in itertools.product(['0.1', '0.3', '0.5'], ['fedavg', 'median']):
            add('P1', 'insider_share', ['--agg', 'tbfl', '--rule', rule, '--insiders', '1',
                                        '--insider_pick', 'median', '--insider_share', w,
                                        '--seed', str(s)] + R50)
        add('P1', 'insider_share', ['--agg', 'tbfl', '--insiders', '1', '--insider_attack', 'none',
                                    '--insider_pick', 'median', '--insider_share', '0.5',
                                    '--seed', str(s)] + R50)
        # Gate seguido da mediana sob Sybils idênticos (composição medida, não inferida)
        for S in [5, 10, 15]:
            add('P1', 'gate_median', ['--agg', 'tbfl', '--rule', 'median', '--sybils', str(S),
                                      '--seed', str(s)] + R50)
    for s in SEEDS:
        # D8 (P2): insiders em conluio com ataques otimizados
        for atk, rule in itertools.product(['alie', 'ipm'], ['fedavg'] + ROBUST):
            add('P2', 'insider_opt', ['--agg', 'tbfl', '--rule', rule, '--insiders', '2',
                                      '--insider_attack', atk, '--seed', str(s)] + R50)
        # Varredura de sigma com maioria de Sybils (P2)
        for sg, agg in itertools.product(['0.1', '0.3'], ['median', 'krum', 'foolsgold']):
            add('P2', 'sigma_sweep', ['--agg', agg, '--sybils', '10', '--sybil_diversity', sg,
                                      '--seed', str(s)] + R50)
    return b


def baseline_jobs():
    """D5: centralizado e local-only com orçamento igual a 100 rodadas (300 épocas)."""
    j = []
    for s in SEEDS:
        for mode in ['central_fed', 'local']:
            j.append(('P1', 'baseline', [mode, s, '300', '15']))
        for mode in ['central_adm', 'central_pat']:
            j.append(('P1', 'baseline', [mode, s, '300', '15']))
    return j


def tag_exists(args):
    """Reproduz a tag de run_experiment.py lendo o meta.json esperado (retomada)."""
    out = subprocess.run([PY, os.path.join(HERE, 'run_experiment.py'), '--print_tag'] + args,
                         capture_output=True, text=True)
    tag = out.stdout.strip().splitlines()[-1] if out.returncode == 0 and out.stdout.strip() else None
    return tag, tag is not None and os.path.exists(os.path.join(OUT, f'{tag}_meta.json'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--only', choices=['P1', 'P2'])
    ap.add_argument('--no_baselines', action='store_true')
    a = ap.parse_args()
    workers = int(os.environ.get('TBFL_WORKERS', 10))

    exp = [j for j in blocks() if a.only in (None, j[0])]
    base = [] if a.no_baselines else [j for j in baseline_jobs() if a.only in (None, j[0])]
    if a.list:
        from collections import Counter
        c = Counter((p, n) for p, n, _ in exp + base)
        for (p, n), k in sorted(c.items()):
            print(f'{p} {n:16s} {k:4d}')
        print('total', len(exp) + len(base))
        return

    os.makedirs(os.path.join(OUT, 'logs'), exist_ok=True)
    os.makedirs(os.path.join(OUT, 'baselines'), exist_ok=True)
    sys.path.insert(0, HERE)
    from run_experiment import load_federation
    for s in SEEDS:
        load_federation(CSV, 10, 0.5, s, CACHE, 0.1, 'patient')
        print(f'federação seed {s} pronta', flush=True)

    slots = queue.Queue()
    for off in range(0, N_ACCOUNTS - SLOT + 1, SLOT):
        slots.put(off)

    def run_exp(job):
        prio, name, args = job
        tag, done = tag_exists(args)
        if done:
            return f'{name}:{tag}', 'pulado'
        chain = 'tbfl' in args
        off = slots.get() if chain else None
        try:
            extra = ['--account_offset', str(off)] if chain else []
            log = open(os.path.join(OUT, 'logs', f'{tag}.log'), 'w')
            t0 = time.time()
            rc = subprocess.call([PY, os.path.join(HERE, 'run_experiment.py'), '--out', OUT,
                                  '--cache', CACHE] + args + extra,
                                 stdout=log, stderr=subprocess.STDOUT)
            return f'{name}:{tag}', ('ok' if rc == 0 else f'ERRO {rc}') + f' {(time.time()-t0)/60:.0f} min'
        finally:
            if chain:
                slots.put(off)

    def run_base(job):
        _, name, (mode, s, ep, every) = job
        tag = f'{mode}_ep{ep}_seed{s}'
        if os.path.exists(os.path.join(OUT, 'baselines', f'{tag}.csv')):
            return f'{name}:{tag}', 'pulado'
        log = open(os.path.join(OUT, 'logs', f'baseline_{tag}.log'), 'w')
        t0 = time.time()
        rc = subprocess.call([PY, os.path.join(HERE, 'run_baselines.py'), '--mode', mode,
                              '--seed', str(s), '--epochs', ep, '--every', every,
                              '--cache', CACHE, '--out', os.path.join(OUT, 'baselines')],
                             stdout=log, stderr=subprocess.STDOUT)
        return f'{name}:{tag}', ('ok' if rc == 0 else f'ERRO {rc}') + f' {(time.time()-t0)/60:.0f} min'

    # Baselines longos entram cedo, intercalados, para não ficarem no fim da fila
    jobs = []
    for i, j in enumerate(exp):
        if base and i % 15 == 0:
            jobs.append(('b', base.pop(0)))
        jobs.append(('e', j))
    jobs += [('b', j) for j in base]
    print(f'inicio {time.strftime("%d/%m %H:%M")}: {len(jobs)} jobs, {workers} workers', flush=True)
    with ThreadPoolExecutor(workers) as ex:
        from concurrent.futures import as_completed
        futs = [ex.submit(run_exp if k == 'e' else run_base, j) for k, j in jobs]
        for i, f in enumerate(as_completed(futs), 1):     # na ordem de término
            tag, st = f.result()
            print(f'{time.strftime("%d/%m %H:%M")} [{i}/{len(futs)}] {tag}: {st}', flush=True)
    print(f'fim {time.strftime("%d/%m %H:%M")}', flush=True)


if __name__ == '__main__':
    main()
