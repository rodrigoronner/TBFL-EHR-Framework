"""
Baselines não federados (v2), com o mesmo MLP, otimizador e conjunto de features.

  --mode central_fed  treino centralizado nos mesmos dados de treino da federação
                      (união dos treinos locais já balanceados), avaliado no mesmo teste global
  --mode local        cada cliente treina sozinho; avaliado no teste local e no teste global
  --mode central_adm  split 80/20 global por internação + SMOTETomek global
  --mode central_pat  split 80/20 global por paciente (subject_id) + SMOTETomek global;
                      comparado a central_adm, mede o efeito de pacientes repetidos

Revisão R1: os modos central_fed e local usam a federação por paciente (--split patient)
com 10% de validação por cliente antes do reamostragem. Com --epochs 300 --every 15, o
centralizado recebe o mesmo orçamento de gradiente que 100 rodadas federadas com 3 épocas
locais (cada rodada = 3 épocas sobre a união dos treinos), avaliado nos pontos equivalentes
às rodadas 5, 10, ..., 100. A validação registra val_auc em cada ponto (parada antecipada).

Exemplo:
  python run_baselines.py --mode central_fed --seed 0 --epochs 30
  python run_baselines.py --all            # todos os modos, seeds 0-4, em paralelo
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
from imblearn.combine import SMOTETomek
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from run_experiment import load_federation
from tbfl_data import NUMERIC, load_features
from tbfl_fl import MLP, get_flat, train_fedprox, evaluate, calibration_report
import json

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, '..', 'data', 'mortalidade_features.csv')
SUBJECT_MAP = os.path.join(HERE, '..', 'data', 'hadm_subject_map.csv')
MODES = ['central_fed', 'local', 'central_adm', 'central_pat']


def fit(X, y, X_eval, y_eval, epochs, args, gen, every=1, X_val=None, y_val=None):
    """Treina o MLP do zero (mu=0, ou seja, SGD simples) e avalia a cada `every` épocas.
    Com validação, registra val_auc e devolve também o modelo da melhor época em validação."""
    model = MLP(X.shape[1])
    Xt, yt = torch.as_tensor(X), torch.as_tensor(y, dtype=torch.float32)
    hist, best, best_auc = [], None, -1.0
    for ep in range(1, epochs + 1):
        train_fedprox(model, Xt, yt, get_flat(model), args, gen)
        if ep % every == 0 or ep == epochs:
            m = evaluate(model, X_eval, y_eval)
            m['epoch'] = ep
            if X_val is not None:
                mv = evaluate(model, X_val, y_val)
                m['val_auc'], m['val_auprc'] = mv['auc'], mv['auprc']
                if mv['auc'] > best_auc:
                    best_auc, best = mv['auc'], {k: v.clone() for k, v in model.state_dict().items()}
            hist.append(m)
    best_model = None
    if best is not None:
        best_model = MLP(X.shape[1])
        best_model.load_state_dict(best)
    return model, hist, best_model


def global_split(group, seed, test_size=0.2):
    X, y, names = load_features(CSV)
    rng_state = seed
    if group == 'patient':
        hadm = pd.read_csv(CSV, usecols=['hadm_id'])['hadm_id']
        subj = hadm.map(pd.read_csv(SUBJECT_MAP).set_index('hadm_id')['subject_id']).values
        tr, te = next(GroupShuffleSplit(1, test_size=test_size, random_state=rng_state)
                      .split(X, y, groups=subj))
    else:
        tr, te = train_test_split(np.arange(len(y)), test_size=test_size, stratify=y,
                                  random_state=rng_state)
    mu = X[tr][:, :len(NUMERIC)].mean(0)
    sd = X[tr][:, :len(NUMERIC)].std(0) + 1e-8
    X = X.copy()
    X[:, :len(NUMERIC)] = (X[:, :len(NUMERIC)] - mu) / sd
    X_bal, y_bal = SMOTETomek(random_state=seed).fit_resample(X[tr], y[tr])
    return X_bal.astype(np.float32), y_bal.astype(np.float32), X[te], y[te].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=MODES)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--split', default='patient', choices=['patient', 'admission'])
    ap.add_argument('--val_frac', type=float, default=0.1)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=0.01)
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--workers', type=int, default=int(os.environ.get('TBFL_WORKERS', 8)))
    ap.add_argument('--cache', default=os.environ.get('TBFL_CACHE', os.path.join(HERE, '..', 'data', 'cache')))
    ap.add_argument('--out', default=os.path.join(HERE, '..', 'results', 'baselines'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if a.all:
        jobs = [(m, s) for m in MODES for s in range(5)]

        def run(job):
            m, s = job
            log = open(os.path.join(a.out, f'{m}_seed{s}.log'), 'w')
            rc = subprocess.call([sys.executable, __file__, '--mode', m, '--seed', str(s),
                                  '--epochs', str(a.epochs), '--every', str(a.every),
                                  '--split', a.split, '--val_frac', str(a.val_frac),
                                  '--cache', a.cache, '--out', a.out],
                                 stdout=log, stderr=subprocess.STDOUT)
            return f'{m}_seed{s}', rc

        with ThreadPoolExecutor(a.workers) as ex:
            for tag, rc in ex.map(run, jobs):
                print(f'{tag}: {"ok" if rc == 0 else "ERRO " + str(rc)}', flush=True)
        return

    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    args = {'local_ep': 1, 'bs': a.bs, 'lr': a.lr, 'mu': 0.0}
    tag = f'{a.mode}_ep{a.epochs}_seed{a.seed}'
    fed = lambda: load_federation(CSV, 10, 0.5, a.seed, a.cache, a.val_frac, a.split)

    if a.mode == 'central_fed':
        clients, X_test, y_test, _ = fed()
        X = np.concatenate([c['X_train'] for c in clients])
        y = np.concatenate([c['y_train'] for c in clients])
        X_val = np.concatenate([c['X_val'] for c in clients]) if a.val_frac > 0 else None
        y_val = np.concatenate([c['y_val'] for c in clients]) if a.val_frac > 0 else None
        model, hist, best = fit(X, y, X_test, y_test, a.epochs, args, gen, a.every, X_val, y_val)
        pd.DataFrame(hist).to_csv(os.path.join(a.out, f'{tag}.csv'), index=False)
        if X_val is not None:
            cal, curves = calibration_report(model, X_val, y_val, X_test, y_test, float(y.mean()))
            calb, _ = calibration_report(best, X_val, y_val, X_test, y_test, float(y.mean()))
            json.dump({'last': cal, 'best_val': calb, 'best_val_test': evaluate(best, X_test, y_test),
                       'curves_last': curves}, open(os.path.join(a.out, f'{tag}_calib.json'), 'w'),
                      indent=1, default=float)

    elif a.mode == 'local':
        clients, X_test, y_test, _ = fed()
        rows = []
        for k, c in enumerate(clients):
            kv = {'X_val': c['X_val'], 'y_val': c['y_val']} if a.val_frac > 0 else {}
            model, hist, best = fit(c['X_train'], c['y_train'], c['X_test'], c['y_test'],
                                    a.epochs, args, gen, every=a.every, **kv)
            g = evaluate(model, X_test, y_test)
            row = {'client': k, 'pos_rate': float(c['y_test'].mean()),
                   'local_auc': hist[-1]['auc'], 'local_auprc': hist[-1]['auprc'],
                   'local_brier': hist[-1]['brier'],
                   'global_auc': g['auc'], 'global_auprc': g['auprc'],
                   'global_recall': g['recall'], 'global_precision': g['precision']}
            if best is not None:
                lb = evaluate(best, c['X_test'], c['y_test'])
                row.update(best_epoch=int(max(hist, key=lambda m: m['val_auc'])['epoch']),
                           local_auc_bestval=lb['auc'], local_auprc_bestval=lb['auprc'])
            rows.append(row)
            print(f'[{tag}] client {k}: local AUC={hist[-1]["auc"]:.4f} '
                  f'global AUC={g["auc"]:.4f}', flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(a.out, f'{tag}.csv'), index=False)

    else:
        X, y, X_te, y_te = global_split('patient' if a.mode == 'central_pat' else 'admission',
                                        a.seed)
        _, hist, _ = fit(X, y, X_te, y_te, a.epochs, args, gen, a.every)
        d = pd.DataFrame(hist)
        d['test_n'], d['test_pos'] = len(y_te), int(y_te.sum())
        d.to_csv(os.path.join(a.out, f'{tag}.csv'), index=False)

    if a.mode != 'local':
        last = hist[-1]
        print(f'[{tag}] epoch {last["epoch"]}: AUC={last["auc"]:.4f} '
              f'AUPRC={last["auprc"]:.4f} Rec={last["recall"]:.3f}', flush=True)


if __name__ == '__main__':
    main()
