"""
Executa uma simulação federada (v2).

  --agg tbfl     FedAvg ponderado + verificação de identidade on-chain (proposto)
  --agg fedavg   FedAvg ponderado sem verificação (baseline desprotegido)
  --agg median | trimmed | krum   agregadores robustos sem verificação
  --agg foolsgold                 defesa anti-Sybil por similaridade (Fung et al., 2020)
  --agg normclip                  limite de norma dos deltas (mediana da rodada) + FedAvg
  --agg tbfl --rule median        gate de identidade combinado com uma regra robusta
  --sybil_mode labelflip          Sybils plausíveis: treinam o modelo global com rótulos invertidos

Exemplo:
  python run_experiment.py --agg tbfl --sybils 5 --seed 0 --rounds 100
"""
import argparse
import json
import os
import pickle
import time

import numpy as np
import pandas as pd
import torch

from tbfl_data import build_federation
from tbfl_fl import (MLP, get_flat, set_flat, train_fedprox, evaluate, sybil_updates,
                     agg_fedavg, agg_median, agg_trimmed_mean, agg_krum, agg_foolsgold, agg_normclip,
                     craft_insider_updates, calibration_report)

HERE = os.path.dirname(os.path.abspath(__file__))


def load_federation(csv, n_clients, alpha, seed, cache_dir, val_frac=0.0, split='admission'):
    os.makedirs(cache_dir, exist_ok=True)
    val = f'_v{val_frac:g}' if val_frac > 0 else ''
    spl = '_pat' if split == 'patient' else ''
    path = os.path.join(cache_dir, f'fed_k{n_clients}_a{alpha}_s{seed}{val}{spl}.pkl')
    if os.path.exists(path):
        return pickle.load(open(path, 'rb'))
    fed = build_federation(csv, n_clients, alpha, seed, val_frac=val_frac, split=split)
    pickle.dump(fed, open(path, 'wb'))
    return fed


def make_tag(a):
    """Nome dos arquivos de saída; usado também por run_r1.py para retomar a grade."""
    div = f'_div{a.sybil_diversity:g}' if a.sybil_diversity > 0 else ''
    rule = f'-{a.rule}' if a.agg == 'tbfl' and a.rule != 'fedavg' else ''
    mode = '_flip' if a.sybil_mode == 'labelflip' else ''
    val = f'_val{a.val_frac:g}' if a.val_frac != 0.1 else ''
    ins = ''
    if a.insiders > 0:
        ins = f'_ins{a.insiders}'
        ins += '' if a.insider_attack == 'labelflip' else f'-{a.insider_attack}'
        ins += '' if a.insider_attack != 'ipm' else f'{a.ipm_eps:g}'
        ins += '' if a.insider_pick == 'largest' else f'-{a.insider_pick}'
        ins += '' if a.insider_share is None else f'-w{a.insider_share:g}'
    dec = f'_decl{a.declared_size}' if a.declared_size is not None else ''
    proto = '' if (a.split, a.weighting) == ('patient', 'raw') else f'_{a.split[:3]}-{a.weighting[:3]}'
    tag = f'{a.agg}{rule}_S{a.sybils}{div}{mode}{ins}{dec}{val}{proto}_seed{a.seed}'
    return tag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--agg', default='tbfl',
                    choices=['tbfl', 'fedavg', 'median', 'trimmed', 'krum', 'foolsgold',
                             'normclip'])
    ap.add_argument('--rule', default='fedavg', choices=['fedavg', 'median', 'trimmed', 'krum'],
                    help='regra de agregação aplicada às atualizações admitidas pelo gate (tbfl)')
    ap.add_argument('--sybil_mode', default='random', choices=['random', 'labelflip'],
                    help='random = vetor N(0, I); labelflip = treino com rótulos invertidos')
    ap.add_argument('--insiders', type=int, default=0,
                    help='hospitais credenciados que se tornam maliciosos a partir de attack_start')
    ap.add_argument('--insider_attack', default='labelflip', choices=['labelflip', 'alie', 'ipm', 'none'],
                    help='labelflip = treino com rótulos invertidos; alie/ipm = atualização otimizada '
                         'em conluio (onisciente); none = honestos, só o peso declarado muda')
    ap.add_argument('--insider_pick', default='largest', choices=['largest', 'median'],
                    help='quais hospitais são os insiders (por n_k bruto)')
    ap.add_argument('--insider_share', type=float, default=None,
                    help='parcela total do peso FedAvg declarada pelos insiders (ex.: 0.1, 0.3, 0.5); '
                         'padrão: o próprio n_k')
    ap.add_argument('--ipm_eps', type=float, default=0.5)
    ap.add_argument('--sybil_samples', type=int, default=5000,
                    help='amostras de treino de cada Sybil no modo labelflip')
    ap.add_argument('--sybils', type=int, default=0)
    ap.add_argument('--attack_start', type=int, default=10)
    ap.add_argument('--sybil_diversity', type=float, default=0.0,
                    help='0 = Sybils idênticos; >0 = ataque adaptativo (ruído próprio por Sybil)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--rounds', type=int, default=100)
    ap.add_argument('--clients', type=int, default=10)
    ap.add_argument('--alpha', type=float, default=0.5)
    ap.add_argument('--local_ep', type=int, default=3)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=0.01)
    ap.add_argument('--mu', type=float, default=0.01)
    ap.add_argument('--per_client', action='store_true',
                    help='avalia o modelo global no teste local de cada cliente')
    ap.add_argument('--account_offset', type=int, default=0)
    ap.add_argument('--split', default='patient', choices=['patient', 'admission'],
                    help='patient (R1): partição e splits por paciente; admission: protocolo v2')
    ap.add_argument('--weighting', default='raw', choices=['raw', 'balanced'],
                    help='peso n_k do FedAvg: raw = treino local antes do SMOTETomek (R1); '
                         'balanced = depois do reamostragem (protocolo v2)')
    ap.add_argument('--declared_size', type=int, default=None,
                    help='n_k declarado por cada Sybil (padrão: média dos n_k honestos)')
    ap.add_argument('--val_frac', type=float, default=0.1,
                    help='fração do treino de cada cliente reservada para validação, antes do '
                         'reamostragem (parada antecipada e recalibração); R1: 0.1 em todos os runs')
    ap.add_argument('--csv', default=os.path.join(HERE, '..', 'data', 'mortalidade_features.csv'))
    ap.add_argument('--cache', default=os.environ.get('TBFL_CACHE', os.path.join(HERE, '..', 'data', 'cache')))
    ap.add_argument('--out', default=os.path.join(HERE, '..', 'results'))
    ap.add_argument('--print_tag', action='store_true', help='só imprime a tag e sai')
    a = ap.parse_args()
    if a.print_tag:
        print(make_tag(a))
        return

    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    args = {'local_ep': a.local_ep, 'bs': a.bs, 'lr': a.lr, 'mu': a.mu}

    clients, X_test, y_test, names = load_federation(a.csv, a.clients, a.alpha, a.seed, a.cache,
                                                     a.val_frac, a.split)
    if a.val_frac > 0:
        X_val = np.concatenate([c['X_val'] for c in clients])
        y_val = np.concatenate([c['y_val'] for c in clients])
    for c in clients:
        c['Xt'] = torch.as_tensor(c['X_train'])
        c['yt'] = torch.as_tensor(c['y_train'])
    n_honest = len(clients)
    sizes_bal = [len(c['y_train']) for c in clients]
    sizes_raw = [int(c['n_raw']) for c in clients]
    sizes = sizes_raw if a.weighting == 'raw' else sizes_bal
    # Sybils declaram, por padrão, o tamanho médio de um cliente honesto (na mesma escala de peso)
    claimed = a.declared_size if a.declared_size is not None else int(np.mean(sizes))

    model = MLP(len(names))
    global_flat = get_flat(model)
    dim = global_flat.numel()

    chain = None
    honest_addr, sybil_addr = [], []
    if a.agg == 'tbfl':
        from tbfl_chain import Chain
        chain = Chain(account_offset=a.account_offset)
        honest_addr = chain.pool[:n_honest]
        sybil_addr = chain.pool[n_honest:n_honest + a.sybils]
        for k, addr in enumerate(honest_addr):
            if chain.authorize(addr, f'hospital-{k}', 0) is None:
                raise RuntimeError(f'falha ao credenciar o hospital {k}')

    tag = make_tag(a)
    # Insiders: hospitais credenciados que envenenam a própria atualização
    order = sorted(range(n_honest), key=lambda k: -sizes_raw[k])
    if a.insider_pick == 'median':
        mid = n_honest // 2 - a.insiders // 2
        order = order[mid:] + order[:mid]
    insiders = set(order[:a.insiders])
    # Peso declarado (n_k) por hospital; com --insider_share, os insiders declaram, juntos,
    # a parcela pedida do peso total (peso independente da corrupção, R1)
    declared = list(sizes)
    if insiders and a.insider_share is not None:
        others = sum(sizes[k] for k in range(n_honest) if k not in insiders)
        each = a.insider_share * others / (1 - a.insider_share) / len(insiders)
        for k in insiders:
            declared[k] = int(round(each))
    fg_history = {}
    os.makedirs(a.out, exist_ok=True)
    history, client_hist = [], []

    for r in range(1, a.rounds + 1):
        updates, weights, ids, train_t, chain_t = [], [], [], [], []
        n_mismatch = 0
        attacking = a.sybils > 0 and r >= a.attack_start
        insider_on = bool(insiders) and r >= a.attack_start
        if chain is not None:
            n_tx = n_honest + (a.sybils if attacking else 0)
            if chain.open_round(r, expected_tx=n_tx) is None:
                raise RuntimeError(f'falha ao abrir a rodada {r}')
        # Fase 1: treino local de todos os hospitais
        local_w = []
        for k, c in enumerate(clients):
            local = MLP(len(names))
            set_flat(local, global_flat)
            t0 = time.perf_counter()
            flip = insider_on and k in insiders and a.insider_attack == 'labelflip'
            y = 1 - c['yt'] if flip else c['yt']
            local_w.append(train_fedprox(local, c['Xt'], y, global_flat, args, gen))
            train_t.append(time.perf_counter() - t0)
        # Fase 2: insiders em conluio substituem a própria atualização (ALIE / IPM)
        if insider_on and a.insider_attack in ('alie', 'ipm'):
            benign = [w for k, w in enumerate(local_w) if k not in insiders]
            crafted = craft_insider_updates(a.insider_attack, benign, global_flat,
                                            n_honest, len(insiders), a.ipm_eps)
            for k, w in zip(sorted(insiders), crafted):
                local_w[k] = w
        # Fase 3: compromisso on-chain e verificação G4 pelo agregador
        for k, w in enumerate(local_w):
            if chain is not None:
                t1 = time.perf_counter()
                rcpt = chain.submit(honest_addr[k], w, r, declared[k])
                chain_t.append(time.perf_counter() - t1)
                if rcpt is None:
                    # Todo hospital credenciado deve ser admitido: rejeição aqui é falha do teste
                    raise RuntimeError(f'hospital {k} rejeitado na rodada {r}: '
                                       f'{chain.log[-1]["reason"]}')
                # O agregador só usa a atualização se ela corresponder ao compromisso admitido
                if not chain.verify(rcpt, honest_addr[k], w, r, declared[k]):
                    n_mismatch += 1
                    continue
            updates.append(w)
            weights.append(declared[k])
            ids.append(k)

        n_rejected = 0
        if attacking:
            if a.sybil_mode == 'labelflip':
                # O adversário dispõe de dados da mesma distribuição (aqui, amostras do treino
                # de um cliente) e treina o modelo global com os rótulos invertidos
                syb = []
                for j in range(a.sybils):
                    c = clients[j % n_honest]
                    idx = torch.randperm(len(c['yt']), generator=gen)[:a.sybil_samples]
                    local = MLP(len(names))
                    set_flat(local, global_flat)
                    syb.append(train_fedprox(local, c['Xt'][idx], 1 - c['yt'][idx],
                                             global_flat, args, gen))
            else:
                syb = sybil_updates(a.sybils, dim, gen, a.sybil_diversity)
            for j, v in enumerate(syb):
                if chain is not None:
                    if r == a.attack_start:
                        chain.self_authorize(sybil_addr[j], f'sybil-{j}', r)
                    rcpt = chain.submit(sybil_addr[j], v, r, claimed, kind='sybil_submit')
                    if rcpt is None or not chain.verify(rcpt, sybil_addr[j], v, r, claimed):
                        n_rejected += 1
                        continue
                updates.append(v)
                weights.append(claimed)
                ids.append(n_honest + j)

        # Com o gate, nenhum Sybil chega ao agregador: a regra usa os parâmetros sem ataque
        rule_now = a.rule if a.agg == 'tbfl' else a.agg
        tuned = attacking and a.agg != 'tbfl'
        if rule_now in ('tbfl', 'fedavg'):
            global_flat = agg_fedavg(updates, weights)
        elif rule_now == 'median':
            global_flat = agg_median(updates)
        elif rule_now == 'trimmed':
            beta = min(max(a.sybils, 1) / len(updates), 0.49) if tuned else 0.1
            global_flat = agg_trimmed_mean(updates, beta=beta)
        elif rule_now == 'krum':
            global_flat = agg_krum(updates, f=a.sybils if tuned else 1)
        elif rule_now == 'normclip':
            global_flat = agg_normclip(updates, weights, global_flat)
        elif a.agg == 'foolsgold':
            global_flat, fg_w = agg_foolsgold(updates, global_flat, fg_history, ids)

        # Fração do peso de agregação efetivamente atribuída a identidades Sybil
        if a.agg == 'foolsgold':
            wts = np.asarray(fg_w, dtype=float)
        elif rule_now in ('fedavg', 'normclip'):
            wts = np.asarray(weights, dtype=float)
        else:
            wts = None
        sybil_share = (float(wts[[i >= n_honest for i in ids]].sum() / wts.sum())
                       if wts is not None and wts.sum() > 0 else float('nan'))

        set_flat(model, global_flat)
        m = evaluate(model, X_test, y_test)
        if a.val_frac > 0:
            mv = evaluate(model, X_val, y_val)
            m.update(val_auc=mv['auc'], val_auprc=mv['auprc'])
        m.update(round=r, n_aggregated=len(updates), n_rejected=n_rejected,
                 n_hash_mismatch=n_mismatch,
                 sybil_weight_share=sybil_share,
                 avg_train_time=float(np.mean(train_t)),
                 avg_chain_time=float(np.mean(chain_t)) if chain_t else 0.0)
        history.append(m)

        if a.per_client and (r % 5 == 0 or r == 1):
            for k, c in enumerate(clients):
                mc = evaluate(model, c['X_test'], c['y_test'])
                client_hist.append({'round': r, 'client': k, 'auc': mc['auc'],
                                    'auprc': mc['auprc'], 'recall': mc['recall'],
                                    'pos_rate': float(c['y_test'].mean()),
                                    'n_test': len(c['y_test'])})
        if r % 10 == 0:
            print(f'[{tag}] R{r}: AUC={m["auc"]:.4f} AUPRC={m["auprc"]:.4f} '
                  f'Rec={m["recall"]:.3f} Prec={m["precision"]:.3f} agg={len(updates)}',
                  flush=True)

    pd.DataFrame(history).to_csv(os.path.join(a.out, f'{tag}.csv'), index=False)
    if client_hist:
        pd.DataFrame(client_hist).to_csv(os.path.join(a.out, f'{tag}_clients.csv'), index=False)
    if chain is not None:
        pd.DataFrame(chain.log).to_csv(os.path.join(a.out, f'{tag}_chain.csv'), index=False)
    torch.save(model.state_dict(), os.path.join(a.out, f'{tag}_model.pt'))
    calib = None
    if a.val_frac > 0:
        y_bal = np.concatenate([c['y_train'] for c in clients])
        calib, curves = calibration_report(model, X_val, y_val, X_test, y_test, float(y_bal.mean()))
        json.dump(curves, open(os.path.join(a.out, f'{tag}_calib.json'), 'w'), indent=1)
    w_raw = np.asarray(sizes_raw, float) / sum(sizes_raw)
    w_bal = np.asarray(sizes_bal, float) / sum(sizes_bal)
    meta = vars(a) | {'features': names, 'client_sizes_balanced': sizes_bal,
                      'fedavg_share_raw': w_raw.round(4).tolist(),
                      'fedavg_share_balanced': w_bal.round(4).tolist(),
                      'sybil_declared_size': claimed,
                      'declared_sizes': declared, 'insider_ids': sorted(insiders),
                      'insider_weight_share': (sum(declared[k] for k in insiders) / sum(declared)
                                               if insiders else 0.0),
                      'calibration': calib,
                      'client_patients': [c.get('n_patients') for c in clients],
                      'client_raw': [c['n_raw'] for c in clients],
                      'client_pos_rate_raw': [c['pos_rate_raw'] for c in clients],
                      'test_n': int(len(y_test)), 'test_pos': int(y_test.sum()),
                      'deploy_gas': chain.deploy_gas if chain else None}
    json.dump(meta, open(os.path.join(a.out, f'{tag}_meta.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
