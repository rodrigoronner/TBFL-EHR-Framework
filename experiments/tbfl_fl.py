"""
Núcleo de Federated Learning (v2): modelo, treino local FedProx,
regras de agregação e ataque Sybil.
"""
import numpy as np
import torch
from torch import nn
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score,
                             precision_score, recall_score, f1_score, brier_score_loss,
                             confusion_matrix)


class MLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x)  # logits; sigmoid aplicada na avaliação


def get_flat(model):
    return torch.cat([p.data.view(-1) for p in model.parameters()])


def set_flat(model, flat):
    i = 0
    for p in model.parameters():
        n = p.numel()
        p.data.copy_(flat[i:i + n].view_as(p))
        i += n


def train_fedprox(model, X, y, global_flat, args, gen):
    """Treino local com termo proximal (mu/2)*||w - w_global||^2."""
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=args['lr'], momentum=0.9,
                          weight_decay=1e-5)
    crit = nn.BCEWithLogitsLoss()
    global_params = []
    i = 0
    for p in model.parameters():
        n = p.numel()
        global_params.append(global_flat[i:i + n].view_as(p))
        i += n
    n_samples = len(y)
    for _ in range(args['local_ep']):
        perm = torch.randperm(n_samples, generator=gen)
        for s in range(0, n_samples, args['bs']):
            b = perm[s:s + args['bs']]
            opt.zero_grad()
            loss = crit(model(X[b]).squeeze(1), y[b])
            prox = sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), global_params))
            (loss + args['mu'] / 2 * prox).backward()
            opt.step()
    return get_flat(model)


# ------------------------- Agregadores -------------------------

def agg_fedavg(updates, weights):
    w = torch.tensor(weights, dtype=torch.float32)
    return (torch.stack(updates) * (w / w.sum()).unsqueeze(1)).sum(0)


def agg_median(updates, weights=None):
    return torch.stack(updates).median(0).values


def agg_trimmed_mean(updates, weights=None, beta=0.2):
    U = torch.stack(updates)
    n = U.shape[0]
    k = min(int(np.floor(beta * n)), (n - 1) // 2)
    S = U.sort(0).values
    return S[k:n - k].mean(0)


def agg_krum(updates, weights=None, f=1):
    U = torch.stack(updates)
    n = U.shape[0]
    f = min(f, max((n - 3) // 2, 0))  # Krum exige n > 2f + 2
    d = torch.cdist(U, U) ** 2
    m = max(n - f - 2, 1)
    scores = d.sort(1).values[:, 1:m + 1].sum(1)
    return U[scores.argmin()].clone()


def agg_normclip(updates, weights, global_flat):
    """
    Norm bounding: limita a norma de cada delta à mediana das normas da rodada e aplica o
    FedAvg ponderado aos deltas limitados (defesa por conteúdo simples, sem parâmetro f).
    """
    deltas = [u - global_flat for u in updates]
    norms = torch.stack([d.norm() for d in deltas])
    tau = norms.median()
    clipped = [d * torch.clamp(tau / (n + 1e-12), max=1.0) for d, n in zip(deltas, norms)]
    return global_flat + agg_fedavg(clipped, weights)


def agg_foolsgold(updates, global_flat, history, ids):
    """
    FoolsGold (Fung et al., RAID 2020): pesos por participante a partir da similaridade
    de cosseno entre os históricos acumulados de atualizações (deltas), com "pardoning"
    e função logit. `history` persiste entre rodadas, indexado por `ids`.
    Devolve o novo modelo global e os pesos atribuídos.
    """
    deltas = [u - global_flat for u in updates]
    for i, d in zip(ids, deltas):
        history[i] = history[i] + d if i in history else d.clone()
    H = torch.stack([history[i] for i in ids]).double().numpy()
    n = len(ids)
    Hn = H / (np.linalg.norm(H, axis=1, keepdims=True) + 1e-12)
    cs = Hn @ Hn.T - np.eye(n)
    maxcs = cs.max(1)
    for i in range(n):
        for j in range(n):
            if i != j and maxcs[i] < maxcs[j]:
                cs[i, j] *= maxcs[i] / maxcs[j]
    wv = np.clip(1 - cs.max(1), 0, 1)
    if wv.max() > 0:
        wv = wv / wv.max()
    wv[wv == 1] = 0.99
    with np.errstate(divide='ignore', invalid='ignore'):
        wv = np.log(wv / (1 - wv)) + 0.5
    wv = np.clip(np.nan_to_num(wv, nan=0.0, posinf=1.0, neginf=0.0), 0, 1)
    if wv.sum() == 0:
        return global_flat.clone(), wv
    w = torch.tensor(wv, dtype=torch.float32)
    return global_flat + (torch.stack(deltas) * (w / w.sum()).unsqueeze(1)).sum(0), wv


# ------------------------- Ataque Sybil -------------------------

def sybil_updates(n_sybils, dim, gen, diversity=0.0):
    """
    Um único adversário controla todas as identidades Sybil. Com diversity=0, todas enviam
    o mesmo vetor N(0,1) (ataque coordenado). Com diversity>0 (ataque adaptativo), cada
    Sybil soma ao vetor comum um ruído próprio N(0, diversity^2), reduzindo a similaridade
    entre Sybils (cosseno esperado 1/(1+diversity^2)) para escapar de defesas por similaridade.
    """
    v = torch.randn(dim, generator=gen)
    if diversity <= 0:
        return [v.clone() for _ in range(n_sybils)]
    return [v + diversity * torch.randn(dim, generator=gen) for _ in range(n_sybils)]


def craft_insider_updates(attack, benign, global_flat, n_total, n_mal, ipm_eps=0.5):
    """
    Atualizações de insiders credenciados em conluio, calculadas a partir das atualizações
    benignas da rodada (adversário onisciente: pior caso para a agregação robusta).
      alie: "A Little Is Enough" (Baruch et al., NeurIPS 2019): Δ = μ − z·σ por coordenada,
            com z = Φ⁻¹((n − s)/n), s = ⌊n/2 + 1⌋ − m.
      ipm:  inner-product manipulation (Xie et al., UAI 2020): Δ = −ε·μ.
    Todas as identidades maliciosas enviam o mesmo vetor.
    """
    D = torch.stack([u - global_flat for u in benign])
    mu = D.mean(0)
    if attack == 'alie':
        from scipy.stats import norm
        s = int(np.floor(n_total / 2 + 1)) - n_mal
        z = float(norm.ppf((n_total - s) / n_total))
        delta = mu - z * D.std(0)
    elif attack == 'ipm':
        delta = -ipm_eps * mu
    else:
        raise ValueError(attack)
    return [global_flat + delta for _ in range(n_mal)]


# ------------------------- Avaliação -------------------------

def ece(y, p, bins=10):
    """Expected calibration error com 10 faixas de igual frequência."""
    y = np.asarray(y, float)
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side='right') - 1, 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def reliability(y, p, bins=10):
    """Pontos da curva de calibração (faixas de igual frequência): previsto médio × observado."""
    y = np.asarray(y, float)
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side='right') - 1, 0, bins - 1)
    return [{'bin': b, 'p_mean': float(p[idx == b].mean()), 'y_rate': float(y[idx == b].mean()),
             'n': int((idx == b).sum())} for b in range(bins) if (idx == b).any()]


@torch.no_grad()
def logits(model, X):
    model.eval()
    return model(torch.as_tensor(X)).squeeze(1).numpy().astype(np.float64)


def calibration_report(model, X_val, y_val, X_test, y_test, train_pos_rate):
    """
    Calibração do modelo final no teste (prevalência real):
      raw   probabilidades do modelo (treinado com dados balanceados por SMOTETomek);
      prior correção analítica do viés do reamostragem: logit − logit(π_treino) + logit(π_real),
            com π_real estimada na validação (só exige contagens agregadas);
      platt regressão logística de 2 parâmetros sobre o logit, ajustada na validação.
    """
    from sklearn.linear_model import LogisticRegression
    sig = lambda z: 1 / (1 + np.exp(-z))
    lg = lambda q: np.log(q / (1 - q))
    zv, zt = logits(model, X_val), logits(model, X_test)
    y_val, y_test = np.asarray(y_val).astype(int), np.asarray(y_test).astype(int)
    pi = y_val.mean()
    lr = LogisticRegression(C=1e6).fit(zv.reshape(-1, 1), y_val)
    probs = {'raw': sig(zt),
             'prior': sig(zt - lg(train_pos_rate) + lg(pi)),
             'platt': lr.predict_proba(zt.reshape(-1, 1))[:, 1]}
    out = {'brier_prevalence': float(brier_score_loss(y_test, np.full(len(y_test), pi))),
           'platt_a': float(lr.coef_[0, 0]), 'platt_b': float(lr.intercept_[0])}
    curves = {}
    for k, p in probs.items():
        out[f'brier_{k}'] = float(brier_score_loss(y_test, p))
        out[f'ece_{k}'] = ece(y_test, p)
        out[f'mean_p_{k}'] = float(p.mean())
        curves[k] = reliability(y_test, p)
    out['test_pos_rate'] = float(y_test.mean())
    return out, curves


@torch.no_grad()
def evaluate(model, X, y, threshold=0.5):
    model.eval()
    p = torch.sigmoid(model(torch.as_tensor(X)).squeeze(1)).numpy()
    y = np.asarray(y).astype(int)
    pred = (p >= threshold).astype(int)
    out = {
        'accuracy': accuracy_score(y, pred),
        'precision': precision_score(y, pred, zero_division=0),
        'recall': recall_score(y, pred, zero_division=0),
        'f1': f1_score(y, pred, zero_division=0),
        'brier': brier_score_loss(y, p),
    }
    if len(np.unique(y)) > 1:
        out['auc'] = roc_auc_score(y, p)
        out['auprc'] = average_precision_score(y, p)
    else:
        out['auc'] = out['auprc'] = float('nan')
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out.update(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
               fnr=fn / max(fn + tp, 1))
    return out
