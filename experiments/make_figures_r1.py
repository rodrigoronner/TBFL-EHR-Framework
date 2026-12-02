"""
Figuras da revisão R1 (protocolo por paciente, pesos brutos, 5 seeds), a partir de results_r1/.
Reaproveita o estilo de make_figures.py. Nenhum valor é sintetizado: células não executadas
aparecem como '--', e células inferidas (o gate rejeita antes de ver o conteúdo) levam a marca †.

Consolidação pedida pelo R3 (antigas Figs. 7-9): o mapa de calor traz os valores finais de todas
as defesas; uma única figura de 4 painéis traz a dinâmica (S=10 por rodada, peso do FoolsGold),
os Sybils com rótulos invertidos e os insiders credenciados por peso.
"""
import glob
import json
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('TBFL_OUT', os.path.join(HERE, '..', 'results_r1'))
sys.path.insert(0, HERE)

import make_figures as mf  # noqa: E402
from make_figures import (BLUE, COLOR, FLIP, INK, INK2, LABEL, MARKER, NEUTRAL, ORANGE,  # noqa: E402
                          TEXTWIDTH_IN, W2, W3, Line2D, Patch, agg_handles, band, legend_strip,
                          np, panel, pd, plt, save)

RES = mf.RES
CACHE = os.environ.get('TBFL_CACHE', os.path.expanduser('~/tbfl_work/cache'))
FIG = mf.FIG


def load(tag, rounds=None):
    out = []
    for f in sorted(glob.glob(os.path.join(glob.escape(RES), f'{tag}_seed[0-9].csv'))):
        d = pd.read_csv(f)
        if rounds is None or d['round'].max() == rounds:
            d['seed'] = int(f.rsplit('seed', 1)[1].split('.')[0])
            out.append(d)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def baseline(tag):
    fs = sorted(glob.glob(os.path.join(glob.escape(RES), 'baselines', f'{tag}_seed[0-9].csv')))
    return pd.concat([pd.read_csv(f).assign(seed=int(f.rsplit('seed', 1)[1].split('.')[0]))
                      for f in fs], ignore_index=True) if fs else pd.DataFrame()


def final(tag, r=50):
    d = load(tag)
    if d.empty:
        return None
    return d[d['round'] == r].sort_values('seed')


def main():
    rep = {}
    # ---------------- dados (seed 0) ----------------
    meta = json.load(open(os.path.join(RES, 'tbfl_S0_seed0_meta.json')))
    fed0 = pickle.load(open(os.path.join(CACHE, 'fed_k10_a0.5_s0_v0.1_pat.pkl'), 'rb'))[0]
    raw = np.array([c['n_raw'] + len(c['y_val']) + len(c['y_test']) for c in fed0])  # internações
    pos = np.array(meta['client_pos_rate_raw']) * 100
    prev = meta['test_pos'] / meta['test_n']
    k = np.arange(1, len(raw) + 1)
    fig, ax = panel(W2)
    ax.bar(k, raw / 1e3, color=BLUE, width=0.7)
    ax.set_xlabel('Client'); ax.set_ylabel(r'Admissions ($\times 10^3$)'); ax.set_xticks(k)
    ax.grid(axis='x', visible=False)
    save(fig, 'data_a_sizes')
    fig, ax = panel(W2)
    ax.bar(k, pos, color=BLUE, width=0.7)
    ax.axhline(prev * 100, color=INK2, ls='--', lw=0.8)
    ax.text(10.45, prev * 100 + 0.4, 'pooled', ha='right', color=INK2, fontsize=7)
    ax.set_xlabel('Client'); ax.set_ylabel('In-hospital mortality (%)'); ax.set_xticks(k)
    ax.grid(axis='x', visible=False)
    save(fig, 'data_b_mortality')
    rep['data_seed0'] = {'test_n': meta['test_n'], 'test_pos': meta['test_pos'],
                         'client_pos_pct': pos.round(2).tolist()}

    # ---------------- Exp. 1: curvas de aprendizado ----------------
    m = load('tbfl_S0', rounds=100)
    cen = baseline('central_fed_ep300')
    cen['round'] = cen['epoch'] / 3
    sel = m.loc[m.groupby('seed')['val_auc'].idxmax()]
    rep['tbfl_selected_rounds'] = sel['round'].astype(int).tolist()
    for col, name, ylab in [('auc', 'conv_a_auc', 'AUC-ROC'), ('auprc', 'conv_b_auprc', 'AUPRC'),
                            ('brier', 'conv_c_brier', 'Brier score (raw)')]:
        fig, ax = panel()
        band(ax, m, col, BLUE)
        g = cen.groupby('round')[col].mean()
        ax.plot(g.index, g.values, color=INK2, ls='--', lw=0.9)
        if col == 'auprc':
            ax.axhline(prev, color=NEUTRAL, ls=':', lw=0.9)
        for r in sel['round']:
            ax.axvline(r, color=BLUE, lw=0.4, alpha=0.5)
        ax.set_xlabel('Communication round'); ax.set_ylabel(ylab); ax.set_xlim(0, 100)
        save(fig, name)
    legend_strip([Line2D([], [], color=BLUE, label='TBFL, no attack (mean ± SD, 5 seeds)'),
                  Line2D([], [], color=INK2, ls='--', label='Centralized, same budget'),
                  Line2D([], [], color=BLUE, lw=0.5, label='Round selected by validation'),
                  Line2D([], [], color=NEUTRAL, ls=':', label='Prevalence')],
                 'conv_legend', ncol=4)

    # ---------------- calibração (TBFL, rodada 100) ----------------
    fig, axs = plt.subplots(1, 3, figsize=(TEXTWIDTH_IN, 1.65), sharey=True)
    for ax, (kind, lab) in zip(axs, [('raw', 'Raw'), ('prior', 'Prior correction'),
                                     ('platt', 'Platt scaling')]):
        for s in range(5):
            p = os.path.join(RES, f'tbfl_S0_seed{s}_calib.json')
            if not os.path.exists(p):
                continue
            b = pd.DataFrame(json.load(open(p))[kind])
            ax.plot(b['p_mean'], b['y_rate'], color=BLUE, marker='o', lw=0.8, alpha=0.8, ms=2.5)
        ax.plot([1e-4, 1], [1e-4, 1], color=NEUTRAL, ls=':', lw=0.9)
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xlim(1e-4, 1); ax.set_ylim(1e-4, 1)
        ax.set_title(lab, fontsize=8); ax.set_xlabel('Mean predicted risk')
    axs[0].set_ylabel('Observed mortality')
    fig.tight_layout(w_pad=0.6)
    save(fig, 'calib_reliability')

    # ---------------- ROC/PR e matriz de confusão (rodada 100) ----------------
    from sklearn.metrics import precision_recall_curve, roc_curve
    import torch
    from tbfl_fl import MLP
    fin = m[m['round'] == 100]
    r0 = fin[fin['seed'] == 0].iloc[0]
    cm = np.array([[r0.tn, r0.fp], [r0.fn, r0.tp]], dtype=int)
    rep['confusion_seed0_r100'] = cm.tolist()
    fig, ax = panel()
    ax.imshow(cm / cm.sum(1, keepdims=True), cmap='Blues', vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            frac = cm[i, j] / cm[i].sum()
            ax.text(j, i, f'{cm[i, j]:,}\n({frac * 100:.1f}%)', ha='center', va='center',
                    fontsize=7, color='white' if frac > 0.5 else INK)
    ax.set_xticks([0, 1], ['Survived', 'Died']); ax.set_yticks([0, 1], ['Survived', 'Died'])
    ax.set_xlabel('Predicted'); ax.set_ylabel('Observed'); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    save(fig, 'clin_a_confusion')
    curves = []
    for s in range(5):
        mp = os.path.join(RES, f'tbfl_S0_seed{s}_model.pt')
        cp = os.path.join(CACHE, f'fed_k10_a0.5_s{s}_v0.1_pat.pkl')
        if not (os.path.exists(mp) and os.path.exists(cp)):
            continue
        obj = pickle.load(open(cp, 'rb'))
        X_test, y_test, names = obj[1], obj[2], obj[3]
        model = MLP(len(names)); model.load_state_dict(torch.load(mp)); model.eval()
        with torch.no_grad():
            p = torch.sigmoid(model(torch.as_tensor(X_test)).squeeze(1)).numpy()
        curves.append((roc_curve(y_test, p), precision_recall_curve(y_test, p)))
    rep['roc_pr_seeds'] = len(curves)
    fig, ax = panel()
    for (fpr, tpr, _), _pr in curves:
        ax.plot(fpr, tpr, color=BLUE, lw=0.9, alpha=0.7)
    ax.plot([0, 1], [0, 1], color=NEUTRAL, ls=':', lw=0.9)
    ax.set_xlabel('False-positive rate'); ax.set_ylabel('True-positive rate')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
    save(fig, 'clin_b_roc')
    fig, ax = panel()
    for _roc, (prec, rec, _) in curves:
        ax.plot(rec, prec, color=BLUE, lw=0.9, alpha=0.7)
    ax.axhline(prev, color=NEUTRAL, ls=':', lw=0.9)
    ax.set_xlabel('Recall'); ax.set_ylabel('Precision'); ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
    save(fig, 'clin_c_pr')

    # ---------------- cliente a cliente (seed 0) ----------------
    loc = baseline('local_ep300')
    cl = pd.read_csv(os.path.join(RES, 'tbfl_S0_seed0_clients.csv'))
    cl = cl[cl['round'] == cl['round'].max()].set_index('client')
    l0 = loc[loc['seed'] == 0].set_index('client')
    x = np.arange(1, len(l0) + 1); w = 0.38
    for col, name, ylab in [('auc', 'clients_a_auc', 'AUC-ROC'), ('auprc', 'clients_b_auprc', 'AUPRC')]:
        fig, ax = panel(W2)
        ax.bar(x - w / 2, cl[col], w, color=BLUE)
        ax.bar(x + w / 2, l0['local_' + col], w, color=ORANGE)
        ax.set_xticks(x); ax.set_xlabel('Client (local test set)'); ax.set_ylabel(ylab)
        if col == 'auc':
            ax.set_ylim(0.5, 1)
        ax.grid(axis='x', visible=False)
        save(fig, name)
    legend_strip([Patch(color=BLUE, label='Federated model (TBFL, round 100)'),
                  Patch(color=ORANGE, label='Model trained on the client alone (300 epochs)')],
                 'clients_legend', ncol=2)
    allc = []
    for s in range(5):
        c = pd.read_csv(os.path.join(RES, f'tbfl_S0_seed{s}_clients.csv'))
        c = c[c['round'] == c['round'].max()].set_index('client')
        l = loc[loc['seed'] == s].set_index('client')
        allc.append(pd.DataFrame({'seed': s, 'pos': c['pos_rate'], 'gain': c['auc'] - l['local_auc'],
                                  'n': c['n_test']}))
    allc = pd.concat(allc)
    rep['client_gain'] = {'improved': int((allc['gain'] > 0).sum()), 'pairs': int(len(allc)),
                          'corr_mortality': float(allc[['gain', 'pos']].corr().iloc[0, 1]),
                          'corr_size': float(allc[['gain', 'n']].corr().iloc[0, 1]),
                          'seed0': cl.assign(local=l0['local_auc'])[['pos_rate', 'auc', 'local']]
                          .round(4).reset_index().to_dict('records')}

    # ---------------- mapa de calor (Exp. 2 e 3) ----------------
    rows = [('fedavg', 'FedAvg (unprotected)'), ('median', 'Coordinate-wise median'),
            ('trimmed', 'Trimmed mean'), ('krum', 'Krum'), ('normclip', 'Norm clipping'),
            ('foolsgold', 'FoolsGold'), ('tbfl', 'TBFL (gate + FedAvg)'),
            ('tbfl-median', 'TBFL + median')]
    cols = [(0, ''), (2, ''), (5, ''), (10, ''), (15, ''), (5, '_div1'), (10, '_div1'), (15, '_div1')]
    val = np.full((len(rows), len(cols)), np.nan)
    txt = [[''] * len(cols) for _ in rows]
    heat = {}
    for i, (agg, _) in enumerate(rows):
        for j, (S, suf) in enumerate(cols):
            f, mark = final(f'{agg}_S{S}{suf}'), ''
            if f is None and agg in ('tbfl', 'tbfl-median') and suf:
                f, mark = final(f'{agg}_S{S}'), r'$^{\dagger}$'
            if f is None or (agg == 'tbfl-median' and S == 0):
                txt[i][j] = '--'
                continue
            a = f['auc'].values
            val[i, j] = a.mean()
            txt[i][j] = f"{a.mean():.3f}{mark}\n$\\pm${a.std(ddof=1):.3f}"
            heat[f'{agg}_S{S}{suf}'] = {'mean': float(a.mean()), 'sd': float(a.std(ddof=1)),
                                        'n': int(len(a)), 'inferred': bool(mark)}
    rep['heat'] = heat
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    cmap = LinearSegmentedColormap.from_list('auc', [ORANGE, '#f6f5f1', BLUE])
    norm = TwoSlopeNorm(vmin=0.4, vcenter=0.8, vmax=0.9)
    fig, ax = plt.subplots(figsize=(TEXTWIDTH_IN, 2.75))
    ax.grid(False)
    cmc = cmap.copy(); cmc.set_bad('#ffffff')
    im = ax.imshow(np.ma.masked_invalid(val), cmap=cmc, norm=norm, aspect='auto')
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = val[i, j]
            dark = not np.isnan(v) and (v < 0.5 or v > 0.86)
            ax.text(j, i, txt[i][j], ha='center', va='center', fontsize=5.8, linespacing=1.0,
                    color='white' if dark else (INK2 if np.isnan(v) else INK))
    ax.set_yticks(range(len(rows)), [r[1] for r in rows])
    share = {0: '--', 2: '17%', 5: '33%', 10: '50%', 15: '60%'}
    ax.set_xticks(range(len(cols)), ['' if S == 0 else f'{S}\n({share[S]})' for S, _ in cols])
    ax.xaxis.tick_top(); ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for xx in (0.5, 4.5):
        ax.axvline(xx, color='white', lw=2.5)
    ax.axhline(5.5, color='white', lw=2.5)
    for xx, lab in ((0, 'No\nattack'), (2.5, 'Identical Sybils, $S$ (share)'),
                    (6, r'Adaptive Sybils ($\sigma=1$)')):
        ax.text(xx, -1.45, lab, ha='center', va='bottom', fontsize=7, color=INK)
    cb = fig.colorbar(im, ax=ax, orientation='vertical', fraction=0.025, pad=0.015,
                      ticks=[0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6, length=2)
    cb.set_label('AUC-ROC at round 50', fontsize=7)
    save(fig, 'heat_sybil')

    # ---------------- figura consolidada de ataques (4 painéis) ----------------
    present = ['tbfl', 'fedavg', 'median', 'trimmed', 'krum', 'foolsgold']
    fig, ax = panel(W2, 1.6)
    for agg in present:
        d = load(f'{agg}_S10')
        if not d.empty:
            band(ax, d, 'auc', COLOR[agg], marker=MARKER[agg], every=8)
    ax.axvline(10, color=INK2, ls=':', lw=0.8)
    ax.set_xlabel('Communication round'); ax.set_ylabel('AUC-ROC'); ax.set_ylim(0, 1); ax.set_xlim(1, 50)
    save(fig, 'atk_a_S10')
    legend_strip(agg_handles(present), 'atk_legend', ncol=3)

    fig, ax = panel(W2, 1.6)
    fg = {}
    for suf, c, lab in [('', BLUE, 'Identical'), ('_div1', ORANGE, 'Adaptive')]:
        d = load(f'foolsgold_S5{suf}')
        d = d[d['round'] >= 10]
        band(ax, d, 'sybil_weight_share', c, label=lab, every=8)
        fg[lab] = float(d.groupby('round')['sybil_weight_share'].mean().max())
    rep['foolsgold_max_sybil_weight_S5'] = fg
    ax.set_xlabel('Communication round'); ax.set_ylabel('Weight given to Sybils')
    ax.set_ylim(-0.02, 1.02); ax.set_xlim(10, 50); ax.legend(loc='center right')
    save(fig, 'atk_b_foolsgold')

    defs = ['fedavg', 'median', 'trimmed', 'krum', 'normclip', 'foolsgold', 'tbfl']
    short = {'fedavg': 'Fed-\nAvg', 'median': 'Median', 'trimmed': 'Trim.\nmean', 'krum': 'Krum',
             'normclip': 'Norm\nclip', 'foolsgold': 'Fools-\nGold', 'tbfl': 'TBFL'}
    fig, ax = panel(W2, 1.6)
    xx = np.arange(len(defs)); w = 0.36
    for i, S in enumerate([5, 10]):
        v = [final(f'{a}_S{S}_flip')['auc'].mean() for a in defs]
        e = [final(f'{a}_S{S}_flip')['auc'].std(ddof=1) for a in defs]
        ax.bar(xx + (i - 0.5) * w, v, w, yerr=e, color=FLIP, hatch=None if S == 5 else '////',
               edgecolor='white', lw=0, error_kw={'elinewidth': 0.6, 'capsize': 1.5})
    ax.set_xticks(xx, [short[a] for a in defs], fontsize=6.5)
    ax.set_ylabel('AUC-ROC (round 50)'); ax.set_ylim(0, 1); ax.grid(axis='x', visible=False)
    save(fig, 'atk_c_labelflip')

    fig, ax = panel(W2, 1.6)
    ins = {}
    for g, c, mk, lab in [('tbfl', BLUE, 'o', 'TBFL (gate + FedAvg)'),
                          ('tbfl-median', COLOR['median'], '^', 'TBFL + median')]:
        xs, ms_, sd = [], [], []
        for wv in [0.1, 0.3, 0.5]:
            f = final(f'{g}_S0_ins1-median-w{wv:g}')
            xs.append(wv * 100); ms_.append(f['auc'].mean()); sd.append(f['auc'].std(ddof=1))
            ins[f'{g}_w{wv:g}'] = {'mean': float(f['auc'].mean()), 'sd': float(f['auc'].std(ddof=1))}
        ax.errorbar(xs, ms_, yerr=sd, color=c, marker=mk, capsize=2, elinewidth=0.7,
                    markeredgewidth=0, label=lab)
    ctrl = final('tbfl_S0_ins1-none-median-w0.5')['auc']
    ax.scatter([50], [ctrl.mean()], color=INK2, marker='x', s=16, zorder=3, label='Same weight, no attack')
    ins['control_w0.5'] = {'mean': float(ctrl.mean()), 'sd': float(ctrl.std(ddof=1))}
    rep['insider_weight'] = ins
    ax.set_xlabel("Insider's share of FedAvg weight (%)"); ax.set_ylabel('AUC-ROC (round 50)')
    ax.set_xticks([10, 30, 50]); ax.set_ylim(0, 1); ax.legend(loc='lower left', fontsize=6)
    save(fig, 'atk_d_insider')
    legend_strip([Patch(color=FLIP, label='Label-flipping Sybils: 33% (solid), 50% (hatched)')],
                 'atk_legend2', ncol=1)

    json.dump(rep, open(os.path.join(FIG, 'report_r1_figs.json'), 'w'), indent=1, default=str)
    print(json.dumps(rep, indent=1, default=str)[:5000])


def cost():
    """Custo do FLRegistryRound: gás por operação nas três redes, tempo de rodada por número de
    clientes (benchmark 10-100) e tempo de treino versus commitment."""
    b = pd.read_csv(os.path.join(RES, 'bench_registry_r1.csv'))
    b = b[b['accepted'] & (b['mode'] == 'automine') & (b['clients'] == 10)]
    net = {'Local node': {o: b[b['op'] == o]['gas'].median() for o in ['authorize', 'open_round', 'submit']}}
    for key, lab in [('arbsepolia', 'Arbitrum Sepolia'), ('sepolia', 'Ethereum Sepolia')]:
        t = pd.read_csv(os.path.join(RES, f'testnet_r1_{key}.csv'))
        t = t[t['accepted'].astype(str) == 'True']
        net[lab] = {o: (t[t['op'] == o]['gas'] + t[t['op'] == o].get('gas_l1', 0).fillna(0)).median()
                    for o in ['authorize', 'open_round', 'submit']}
    cols = {'Local node': INK2, 'Arbitrum Sepolia': BLUE, 'Ethereum Sepolia': ORANGE}
    fig, ax = panel()
    x = np.arange(3); w = 0.26
    for i, (lab, v) in enumerate(net.items()):
        ax.bar(x + (i - 1) * w, [v[o] / 1e3 for o in ['authorize', 'open_round', 'submit']], w,
               color=cols[lab])
    ax.set_xticks(x, ['Authorize', 'Open\nround', 'Commit']); ax.set_ylabel(r'Gas ($\times 10^3$)')
    ax.grid(axis='x', visible=False)
    save(fig, 'cost_a_gas_ops')
    legend_strip([Patch(color=c, label=l) for l, c in cols.items()] +
                 [Line2D([], [], color=BLUE, marker='o', label='Automine'),
                  Line2D([], [], color=ORANGE, marker='s', label='1-s blocks')], 'cost_legend', ncol=5)
    r = pd.read_csv(os.path.join(RES, 'bench_registry_r1_rounds.csv'))
    fig, ax = panel()
    for mode, c, mk in [('automine', BLUE, 'o'), ('interval', ORANGE, 's')]:
        g = r[r['mode'] == mode].groupby('clients')['round_time_s']
        ax.errorbar(g.median().index, g.median().values, yerr=g.std().values, color=c, marker=mk,
                    capsize=2, elinewidth=0.7, markeredgewidth=0)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xticks([10, 20, 50, 100], ['10', '20', '50', '100'])
    ax.set_xlabel('Concurrent clients'); ax.set_ylabel('Ledger time per round (s)')
    save(fig, 'cost_b_scaling')
    rep = json.load(open(os.path.join(RES, 'report_r1.json')))['overhead_local']
    vals = [rep['train_s']['mean'], rep['chain_s']['mean']]
    fig, ax = panel()
    ax.scatter([0, 1], vals, color=[BLUE, ORANGE], s=28, zorder=3)
    ax.set_yscale('log'); ax.set_xlim(-0.6, 1.6)
    ax.set_xticks([0, 1], ['Local\ntraining', 'On-chain\ncommitment'])
    ax.set_ylabel('Time per client and round (s)'); ax.grid(axis='x', visible=False)
    for i, v in enumerate(vals):
        ax.text(i, v * 1.3, f'{v:.2f} s' if v >= 1 else f'{v * 1e3:.0f} ms', ha='center', fontsize=7)
    ax.set_ylim(0.01, 30)
    save(fig, 'cost_c_time')
    print({k: {o: float(g) for o, g in v.items()} for k, v in net.items()})


if __name__ == '__main__':
    if 'cost' in sys.argv:
        cost()
    else:
        main()
        cost()
