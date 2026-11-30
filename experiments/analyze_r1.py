"""
Análise da grade R1: gera results_r1/report_r1.json com todos os números citados no artigo
e na resposta aos revisores. Funciona com a grade parcial: condições sem execuções aparecem
com n = 0, e cada número traz o n de seeds em que se baseia.

Convenções:
  - métricas na última rodada (50 nos ataques, 100 no Exp. 1), salvo indicação;
  - média ± desvio-padrão entre seeds;
  - comparações pareadas por seed: média da diferença e IC 95% pela t com n-1 g.l.;
  - clientes e rodadas de uma mesma execução nunca são tratados como independentes.

  python analyze_r1.py [--res ../results_r1]
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
CONTENT = ['fedavg', 'median', 'trimmed', 'krum', 'normclip', 'foolsgold']
ROBUST = ['median', 'trimmed', 'krum']
METRICS = ['auc', 'auprc', 'brier', 'precision', 'recall']


def summ(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return {'n': 0}
    out = {'n': int(len(v)), 'mean': float(v.mean()), 'sd': float(v.std(ddof=1)) if len(v) > 1 else 0.0,
           'min': float(v.min()), 'max': float(v.max())}
    if len(v) > 1:
        h = stats.t.ppf(0.975, len(v) - 1) * out['sd'] / np.sqrt(len(v))
        out['ci95'] = [out['mean'] - h, out['mean'] + h]
    return out


def paired(a, b):
    """Diferença pareada por seed, a − b, sobre as seeds presentes nas duas."""
    seeds = sorted(set(a) & set(b))
    d = [a[s] - b[s] for s in seeds]
    out = summ(d)
    out['seeds'] = seeds
    return out


class Res:
    def __init__(self, res):
        self.res = res
        self.cache = {}

    def runs(self, tag):
        """{seed: DataFrame} para a tag (sem o sufixo _seedN)."""
        if tag not in self.cache:
            out = {}
            for f in glob.glob(os.path.join(glob.escape(self.res), f'{tag}_seed*.csv')):
                rest = os.path.basename(f)[len(tag) + 5:-4]
                if rest.isdigit():
                    out[int(rest)] = pd.read_csv(f)
            self.cache[tag] = out
        return self.cache[tag]

    def meta(self, tag, seed):
        p = os.path.join(self.res, f'{tag}_seed{seed}_meta.json')
        return json.load(open(p)) if os.path.exists(p) else None

    def at(self, tag, rnd, col='auc'):
        return {s: float(d.loc[d['round'] == rnd, col].iloc[0])
                for s, d in self.runs(tag).items() if (d['round'] == rnd).any()}

    def best_val(self, tag, col='auc'):
        out = {}
        for s, d in self.runs(tag).items():
            if 'val_auc' in d and d['val_auc'].notna().any():
                out[s] = float(d.loc[d['val_auc'].idxmax(), col])
        return out

    def cond(self, tag, rnd):
        r = {m: summ(self.at(tag, rnd, m).values()) for m in METRICS}
        r['seeds'] = sorted(self.runs(tag))
        return r


def calib(R, tag):
    rows = [R.meta(tag, s)['calibration'] for s in R.runs(tag) if R.meta(tag, s) and R.meta(tag, s).get('calibration')]
    if not rows:
        return {'n': 0}
    return {k: summ([r[k] for r in rows]) for k in rows[0] if isinstance(rows[0][k], (int, float))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', default=os.path.join(HERE, '..', 'results_r1'))
    a = ap.parse_args()
    R = Res(a.res)
    rep = {}

    # ------------------------------------------------ Exp. 1: sem ataque
    e1 = {'tbfl_R100': R.cond('tbfl_S0', 100), 'tbfl_R50': R.cond('tbfl_S0', 50),
          'tbfl_bestval': {m: summ(R.best_val('tbfl_S0', m).values()) for m in METRICS},
          'tbfl_bestval_round': summ(R.best_val('tbfl_S0', 'round').values()),
          'tbfl_calibration': calib(R, 'tbfl_S0'),
          'clean_ref_R50': {agg: R.cond(f'{agg}_S0', 50) for agg in CONTENT}}
    # FedAvg sem ataque = TBFL sem ataque (o gate admite todos): conferência de identidade
    common = sorted(set(R.at('tbfl_S0', 50)) & set(R.at('fedavg_S0', 50)))
    e1['check_tbfl_equals_fedavg_R50'] = {s: [R.at('tbfl_S0', 50)[s], R.at('fedavg_S0', 50)[s]] for s in common}
    # pesos FedAvg
    shares = [max(R.meta('tbfl_S0', s)['fedavg_share_raw']) for s in R.runs('tbfl_S0')]
    shares_bal = [max(R.meta('tbfl_S0', s)['fedavg_share_balanced']) for s in R.runs('tbfl_S0')]
    e1['largest_share_raw'] = summ(shares)
    e1['largest_share_balanced'] = summ(shares_bal)

    # baselines com orçamento igual
    B = os.path.join(a.res, 'baselines')
    def base(mode):
        out = {}
        for f in glob.glob(os.path.join(glob.escape(B), f'{mode}_ep300_seed*.csv')):
            out[int(f.split('seed')[-1][:-4])] = pd.read_csv(f)
        return out
    cen = base('central_fed')
    fl_last = R.at('tbfl_S0', 100)
    cen_last = {s: float(d['auc'].iloc[-1]) for s, d in cen.items()}
    cen_best = {s: float(d.loc[d['val_auc'].idxmax(), 'auc']) for s, d in cen.items() if 'val_auc' in d}
    cen_e150 = {s: float(d.loc[d['epoch'] == 150, 'auc'].iloc[0]) for s, d in cen.items() if (d['epoch'] == 150).any()}
    e1['central'] = {'auc_last_ep300': summ(cen_last.values()), 'auc_bestval': summ(cen_best.values()),
                     'auc_ep150': summ(cen_e150.values()),
                     'auprc_last': summ([float(d['auprc'].iloc[-1]) for d in cen.values()]),
                     'auprc_bestval': summ([float(d.loc[d['val_auc'].idxmax(), 'auprc']) for d in cen.values() if 'val_auc' in d])}
    cal = {}
    for f in glob.glob(os.path.join(glob.escape(B), 'central_fed_ep300_seed*_calib.json')):
        j = json.load(open(f))
        cal.setdefault('last', []).append(j['last'])
    if cal:
        e1['central']['calibration_last'] = {k: summ([r[k] for r in cal['last']]) for k in cal['last'][0]
                                             if isinstance(cal['last'][0][k], (int, float))}
    e1['paired_fl_minus_central'] = {'last': paired(fl_last, cen_last),
                                     'bestval': paired(R.best_val('tbfl_S0'), cen_best),
                                     'fl_R50_vs_central_ep150': paired(R.at('tbfl_S0', 50), cen_e150)}
    # local-only: média das AUCs locais por seed × AUC federada no teste local de cada cliente
    loc = base('local')
    fl_cli = {}
    for s in R.runs('tbfl_S0'):
        p = os.path.join(a.res, f'tbfl_S0_seed{s}_clients.csv')
        if os.path.exists(p):
            c = pd.read_csv(p)
            c = c[c['round'] == c['round'].max()]
            fl_cli[s] = c
    loc_mean = {s: float(d['local_auc'].mean()) for s, d in loc.items()}
    loc_best = {s: float(d['local_auc_bestval'].mean()) for s, d in loc.items() if 'local_auc_bestval' in d}
    fl_mean = {s: float(c['auc'].mean()) for s, c in fl_cli.items()}
    e1['local'] = {'mean_local_auc_last': summ(loc_mean.values()), 'mean_local_auc_bestval': summ(loc_best.values()),
                   'mean_fl_auc_on_local_tests': summ(fl_mean.values()),
                   'paired_fl_minus_local_last': paired(fl_mean, loc_mean),
                   'paired_fl_minus_local_bestval': paired(fl_mean, loc_best)}
    per_seed = {}
    for s in sorted(set(fl_cli) & set(loc)):
        m = fl_cli[s].merge(loc[s][['client', 'local_auc']], on='client')
        per_seed[s] = {'wins': int((m['auc'] > m['local_auc']).sum()), 'clients': int(len(m))}
    e1['local']['client_wins_per_seed'] = per_seed
    # admissão × paciente (centralizado)
    adm, pat = base('central_adm'), base('central_pat')
    e1['central_split'] = {'admission_last': summ([float(d['auc'].iloc[-1]) for d in adm.values()]),
                           'patient_last': summ([float(d['auc'].iloc[-1]) for d in pat.values()]),
                           'paired_adm_minus_pat_last': paired({s: float(d['auc'].iloc[-1]) for s, d in adm.items()},
                                                               {s: float(d['auc'].iloc[-1]) for s, d in pat.items()})}
    rep['exp1'] = e1

    # ------------------------------------------------ Exp. 2: Sybils idênticos
    ref = {agg: R.at(f'{agg}_S0', 50) for agg in CONTENT}
    ref['tbfl'] = R.at('tbfl_S0', 50)
    e2 = {}
    for agg in CONTENT + ['tbfl']:
        for S in [2, 5, 10, 15]:
            t = f'{agg}_S{S}'
            e2[t] = {'auc': summ(R.at(t, 50).values()), 'auprc': summ(R.at(t, 50, 'auprc').values()),
                     'paired_minus_noattack': paired(R.at(t, 50), ref[agg])}
    # FoolsGold: peso dos Sybils por rodada (R4.6)
    fg = {}
    for S in [2, 5, 10, 15]:
        w = [d.loc[d['round'] >= 10, 'sybil_weight_share'] for d in R.runs(f'foolsgold_S{S}').values()]
        fg[f'S{S}'] = {'max_share_any_round': float(max(x.max() for x in w)) if w else None, 'runs': len(w)}
    e2['foolsgold_sybil_weight_identical'] = fg
    rep['exp2'] = e2

    # ------------------------------------------------ Exp. 3: adaptativos
    e3 = {}
    for agg in ROBUST + ['foolsgold']:
        for S in [5, 10]:
            t = f'{agg}_S{S}_div1'
            e3[t] = {'auc': summ(R.at(t, 50).values()), 'paired_minus_noattack': paired(R.at(t, 50), ref[agg])}
    e3['tbfl_S15_div1'] = {'auc': summ(R.at('tbfl_S15_div1', 50).values()),
                           'paired_minus_noattack': paired(R.at('tbfl_S15_div1', 50), ref['tbfl'])}
    for sg in ['0.1', '0.3']:
        for agg in ['median', 'krum', 'foolsgold']:
            t = f'{agg}_S10_div{sg}'
            e3[t] = {'auc': summ(R.at(t, 50).values())}
    fgw = {}
    for S in [5, 10]:
        runs = R.runs(f'foolsgold_S{S}_div1')
        if runs:
            m = pd.concat([d.set_index('round')['sybil_weight_share'] for d in runs.values()], axis=1).mean(1)
            fgw[f'S{S}'] = {'share_r10': float(m.get(10, np.nan)), 'share_r50': float(m.get(50, np.nan)),
                            'first_round_ge_0.9': int(m[m >= 0.9].index.min()) if (m >= 0.9).any() else None}
    e3['foolsgold_sybil_weight_adaptive'] = fgw
    rep['exp3'] = e3

    # ------------------------------------------------ Exp. 4: rótulos invertidos
    e4 = {}
    for agg in CONTENT + ['tbfl']:
        for S in [5, 10]:
            t = f'{agg}_S{S}_flip'
            e4[t] = {'auc': summ(R.at(t, 50).values()), 'paired_minus_noattack': paired(R.at(t, 50), ref[agg])}
    e4['tbfl_S15_flip'] = {'auc': summ(R.at('tbfl_S15_flip', 50).values()),
                           'paired_minus_noattack': paired(R.at('tbfl_S15_flip', 50), ref['tbfl'])}
    for agg in ['fedavg', 'normclip']:
        for S in [5, 10]:
            t = f'{agg}_S{S}_flip_decl5000'
            e4[t] = {'auc': summ(R.at(t, 50).values()),
                     'paired_minus_mean_declared': paired(R.at(t, 50), R.at(f'{agg}_S{S}_flip', 50))}
    rep['exp4'] = e4

    # ------------------------------------------------ Exp. 5: insiders
    e5 = {}
    rule_tag = lambda rule: 'tbfl' if rule == 'fedavg' else f'tbfl-{rule}'
    for rule in ['fedavg', 'median']:
        for k in [1, 2]:
            t = f'{rule_tag(rule)}_S0_ins{k}'
            e5[t] = {'auc': summ(R.at(t, 50).values()),
                     'per_seed': R.at(t, 50),
                     'insider_share': summ([R.meta(t, s)['insider_weight_share'] for s in R.runs(t)]),
                     'paired_minus_noattack': paired(R.at(t, 50), ref['tbfl'] if rule == 'fedavg' else ref['median'])}
        for w in ['0.1', '0.3', '0.5']:
            t = f'{rule_tag(rule)}_S0_ins1-median-w{w}'
            e5[t] = {'auc': summ(R.at(t, 50).values()), 'per_seed': R.at(t, 50)}
    e5['tbfl_S0_ins1-none-median-w0.5'] = {'auc': summ(R.at('tbfl_S0_ins1-none-median-w0.5', 50).values())}
    for atk in ['alie', 'ipm0.5']:
        for rule in ['fedavg'] + ROBUST:
            t = f'{rule_tag(rule)}_S0_ins2-{atk}'
            e5[t] = {'auc': summ(R.at(t, 50).values()), 'per_seed': R.at(t, 50)}
    rep['exp5'] = e5

    # ------------------------------------------------ calibração em todas as execuções sem ataque
    rep['calibration_clean'] = {agg: calib(R, f'{agg}_S0') for agg in CONTENT + ['tbfl']}

    # ------------------------------------------------ cadeia: admissões e rejeições em todo o treino
    ch = [pd.read_csv(f) for f in glob.glob(os.path.join(glob.escape(a.res), 'tbfl*_chain.csv'))]
    if ch:
        c = pd.concat(ch)
        g = c.groupby('kind').agg(n=('accepted', 'size'), accepted=('accepted', 'sum'))
        rep['chain'] = {'runs': len(ch), 'by_kind': {k: {'n': int(r.n), 'accepted': int(r.accepted)} for k, r in g.iterrows()},
                        'gas_median': {k: float(v) for k, v in c[c.accepted].groupby('kind').gas.median().items()},
                        'latency_ms_median': {k: 1e3 * float(v) for k, v in c[c.accepted].groupby('kind').latency_s.median().items()}}
    # tempo de treino × tempo de cadeia (Exp. 1)
    tt = [d[['avg_train_time', 'avg_chain_time']].mean() for d in R.runs('tbfl_S0').values()]
    if tt:
        t = pd.DataFrame(tt)
        rep['overhead_local'] = {'train_s': summ(t.avg_train_time), 'chain_s': summ(t.avg_chain_time),
                                 'ratio': summ(t.avg_chain_time / t.avg_train_time)}

    # ------------------------------------------------ testnets: cada ataque rejeitado pela regra esperada
    EXPECTED = {
        'forged_vc': 'VC: bad issuer signature', 'replayed_vc_other_subject': 'VC: bad issuer signature',
        'expired_vc': 'VC: expired', 'replayed_vc_same_nonce': 'VC: stale or out-of-order nonce',
        'replayed_vc_after_revocation': 'VC: stale or out-of-order nonce',
        'subject_bound_to_other_institution': 'VC: subject bound to another institution',
        'sybil_submit_no_round': 'round: not the open round', 'sybil_submit': 'access denied',
        'duplicate_same_round': 'round: institution already committed',
        'replay_past_round': 'round: not the open round', 'submit_future_round': 'round: not the open round',
        'late_commitment': 'round: deadline passed', 'submit_after_revocation': 'access denied',
        'old_key_after_rotation': 'access denied'}
    MUST_ACCEPT = ['authorize', 'open_round', 'open_round_short', 'submit', 'revoke',
                   'reissued_vc_after_revocation', 'submit_after_reissue', 'rotate_key', 'new_key_after_rotation']
    rep['testnets'] = {}
    for net in ['arbsepolia', 'sepolia']:
        p = os.path.join(a.res, f'testnet_r1_{net}.csv')
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        d = d[d['op'] != 'estimate_retry']
        bad = []
        for op, msg in EXPECTED.items():
            rows = d[d['op'] == op]
            if rows.empty:
                bad.append(f'{op}: ausente')
            for _, r in rows.iterrows():
                if r['accepted'] or msg not in str(r.get('reason', '')):
                    bad.append(f"{op}: {'aceito' if r['accepted'] else str(r.get('reason', ''))[:70]}")
        for op in MUST_ACCEPT:
            rows = d[d['op'] == op]
            if rows.empty or not rows['accepted'].all():
                bad.append(f'{op}: legítimo não aceito ou ausente')
        acc = d[d['accepted']]
        rr = pd.read_csv(p.replace('.csv', '_rounds.csv'))
        rep['testnets'][net] = {
            'attack_cases': len(EXPECTED), 'violations': bad,
            'gas_median': {k: float(v) for k, v in acc.groupby('op').gas.median().items()},
            'gas_l1_median': {k: float(v) for k, v in acc.groupby('op').gas_l1.median().items()} if 'gas_l1' in acc else {},
            'latency_s_median': {k: float(v) for k, v in acc.groupby('op').latency_s.median().items()},
            'gas_price_gwei_median': float(acc['gas_price_gwei'].median()),
            'round_time_s': summ(rr['round_time_s']), 'g4_verified': int(rr['g4_verified'].sum()),
            'g4_total': int(rr['workers'].sum())}
        print(f'testnet {net}: {len(bad)} violações' + (': ' + '; '.join(bad) if bad else ''))

    out = os.path.join(a.res, 'report_r1.json')
    json.dump(rep, open(out, 'w'), indent=1, default=float)
    n = len([f for f in glob.glob(os.path.join(glob.escape(a.res), '*_meta.json'))])
    print(f'{out}: {n} execuções lidas')


if __name__ == '__main__':
    main()
