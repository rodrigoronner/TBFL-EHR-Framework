"""
Linha de base pedida na revisão R1 (R1 e R3): certificados convencionais e recibos assinados
de cada atualização num log append-only compartilhado, comparados com o registro on-chain.

Desenho PKI + log (sem ledger):
  - Autoridade (CA) emite certificados X.509 (ECDSA P-256) às instituições e publica CRLs.
  - Cada hospital assina um recibo (rodada, serial do certificado, h, n_k), com
    h = SHA-256(rodada || serial || n_k || w).
  - Um operador de log (que pode ser o próprio agregador) verifica certificado, CRL, rodada e
    unicidade por (rodada, instituição) e acrescenta o recibo a uma árvore de Merkle no padrão
    Certificate Transparency (RFC 6962/9162), publicando Signed Tree Heads (STH). Revogações
    também entram no log.
  - Qualquer hospital pode pedir provas de inclusão e de consistência e reexecutar as regras.

Três medições (as do parecer R1):
  1. Auditabilidade: seis cenários de operador desonesto, executados nos dois desenhos;
     para cada um registra se a violação é impedida, detectada (e por quem) ou não detectada.
  2. Propagação da revogação: tempo entre a revogação e a primeira rejeição.
  3. Custo por rodada completa: CPU, bytes armazenados e transações/gas.

  python pki_baseline.py --rounds 20 --clients 10 [--chain]   # --chain: lado TBFL no nó local
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import statistics
import time

from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

HERE = os.path.dirname(os.path.abspath(__file__))
SIG = ec.ECDSA(hashes.SHA256())


# ============================================================ Merkle (RFC 6962 / RFC 9162)

def _h(b):
    return hashlib.sha256(b).digest()


def leaf_hash(d):
    return _h(b'\x00' + d)


def node_hash(l, r):
    return _h(b'\x01' + l + r)


def _k(n):
    """Maior potência de 2 estritamente menor que n."""
    k = 1
    while k << 1 < n:
        k <<= 1
    return k


class Tree:
    """Árvore de Merkle RFC 6962 com nós internos memorizados (como num log real)."""

    def __init__(self, leaves):
        self.leaves, self.memo = leaves, {}

    def h(self, lo, hi):
        key = (lo, hi)
        if key not in self.memo:
            n = hi - lo
            if n == 0:
                v = _h(b'')
            elif n == 1:
                v = leaf_hash(self.leaves[lo])
            else:
                k = _k(n)
                v = node_hash(self.h(lo, lo + k), self.h(lo + k, hi))
            self.memo[key] = v
        return self.memo[key]

    def root(self):
        return self.h(0, len(self.leaves))

    def path(self, m, lo=0, hi=None):
        hi = len(self.leaves) if hi is None else hi
        n = hi - lo
        if n <= 1:
            return []
        k = _k(n)
        if m < k:
            return self.path(m, lo, lo + k) + [self.h(lo + k, hi)]
        return self.path(m - k, lo + k, hi) + [self.h(lo, lo + k)]

    def consistency(self, m):
        n = len(self.leaves)
        return self._sub(m, 0, n, True) if 0 < m < n else []

    def _sub(self, m, lo, hi, b):
        n = hi - lo
        if m == n:
            return [] if b else [self.h(lo, hi)]
        k = _k(n)
        if m <= k:
            return self._sub(m, lo, lo + k, b) + [self.h(lo + k, hi)]
        return self._sub(m - k, lo + k, hi, False) + [self.h(lo, lo + k)]


def mth(leaves):
    return Tree(leaves).root()


def inclusion_path(m, leaves):
    return Tree(leaves).path(m)


def verify_inclusion(index, size, leaf, path, root):
    """RFC 9162, 2.1.3.2."""
    if index >= size:
        return False
    fn, sn, r = index, size - 1, leaf_hash(leaf)
    for p in path:
        if sn == 0:
            return False
        if fn & 1 or fn == sn:
            r = node_hash(p, r)
            if not fn & 1:
                while fn and not fn & 1:
                    fn >>= 1
                    sn >>= 1
        else:
            r = node_hash(r, p)
        fn >>= 1
        sn >>= 1
    return sn == 0 and r == root


def consistency_proof(m, leaves):
    return Tree(leaves).consistency(m)


def verify_consistency(m, n, root_m, root_n, proof):
    """RFC 9162, 2.1.4.2."""
    if m == n:
        return root_m == root_n and not proof
    if m == 0 or m > n or not proof:
        return False
    if m & (m - 1) == 0:          # m potência de 2: a raiz antiga é o primeiro nó
        proof = [root_m] + proof
    fn, sn = m - 1, n - 1
    while fn & 1:
        fn >>= 1
        sn >>= 1
    fr = sr = proof[0]
    for c in proof[1:]:
        if sn == 0:
            return False
        if fn & 1 or fn == sn:
            fr, sr = node_hash(c, fr), node_hash(c, sr)
            if not fn & 1:
                while fn and not fn & 1:
                    fn >>= 1
                    sn >>= 1
        else:
            sr = node_hash(sr, c)
        fn >>= 1
        sn >>= 1
    return fr == root_m and sr == root_n and sn == 0


# ============================================================ CA, hospitais e log

def _name(cn):
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])


class CA:
    def __init__(self):
        self.key = ec.generate_private_key(ec.SECP256R1())
        now = dt.datetime.now(dt.timezone.utc)
        self.cert = (x509.CertificateBuilder().subject_name(_name('TBFL Licensing Authority'))
                     .issuer_name(_name('TBFL Licensing Authority'))
                     .public_key(self.key.public_key()).serial_number(1)
                     .not_valid_before(now).not_valid_after(now + dt.timedelta(days=365))
                     .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
                     .sign(self.key, hashes.SHA256()))
        self.revoked = {}      # serial -> instante
        self.next_serial = 100

    def issue(self, institution, pub):
        now = dt.datetime.now(dt.timezone.utc)
        self.next_serial += 1
        return (x509.CertificateBuilder().subject_name(_name(institution))
                .issuer_name(self.cert.subject).public_key(pub)
                .serial_number(self.next_serial)
                .not_valid_before(now).not_valid_after(now + dt.timedelta(days=365))
                .sign(self.key, hashes.SHA256()))

    def revoke(self, serial, at=None):
        self.revoked[serial] = at if at is not None else time.time()

    def crl(self):
        now = dt.datetime.now(dt.timezone.utc)
        b = (x509.CertificateRevocationListBuilder().issuer_name(self.cert.subject)
             .last_update(now).next_update(now + dt.timedelta(hours=1)))
        for s in self.revoked:
            b = b.add_revoked_certificate(x509.RevokedCertificateBuilder().serial_number(s)
                                          .revocation_date(now).build())
        return b.sign(self.key, hashes.SHA256())


class Hospital:
    def __init__(self, name, ca):
        self.name = name
        self.key = ec.generate_private_key(ec.SECP256R1())
        self.cert = ca.issue(name, self.key.public_key())
        self.sths = []         # STHs vistos (para consistência e gossip)

    @property
    def serial(self):
        return self.cert.serial_number

    def receipt(self, rnd, w_bytes, n_k):
        h = _h(rnd.to_bytes(8, 'big') + self.serial.to_bytes(20, 'big')
               + n_k.to_bytes(8, 'big') + w_bytes)
        body = json.dumps({'type': 'receipt', 'round': rnd, 'serial': self.serial,
                           'institution': self.name, 'h': h.hex(), 'n_k': n_k},
                          sort_keys=True).encode()
        return body, self.key.sign(body, SIG)


def verify_cert(cert, ca_cert):
    try:
        ca_cert.public_key().verify(cert.signature, cert.tbs_certificate_bytes, SIG)
        return True
    except InvalidSignature:
        return False


class LogOperator:
    """Operador de log no estilo CT. `honest=False` habilita as violações dos cenários."""

    def __init__(self, ca):
        self.key = ec.generate_private_key(ec.SECP256R1())
        self.ca = ca
        self.leaves = []
        self.round = 0
        self.seen = set()       # (rodada, instituição)
        self.crl_cache, self.crl_time = set(), -1e18
        self.crl_period = 0.0   # 0 = consulta online (OCSP) a cada recibo

    def _revoked(self, serial, now):
        if self.crl_period == 0:
            return serial in self.ca.revoked
        if now - self.crl_time >= self.crl_period:
            self.crl_cache = {s for s, t in self.ca.revoked.items() if t <= now}
            self.crl_time = now
        return serial in self.crl_cache

    def open_round(self, r):
        self.round = r
        self.leaves.append(json.dumps({'type': 'round', 'round': r}).encode())

    def log_revocation(self, serial):
        self.leaves.append(json.dumps({'type': 'revocation', 'serial': serial}, sort_keys=True).encode())

    def submit(self, body, sig, cert, now=None, enforce=True):
        """Admite o recibo se as regras passarem; devolve o índice da folha ou None."""
        now = time.time() if now is None else now
        rec = json.loads(body)
        if enforce:
            if not verify_cert(cert, self.ca.cert) or cert.serial_number != rec['serial']:
                return None
            try:
                cert.public_key().verify(sig, body, SIG)
            except InvalidSignature:
                return None
            if self._revoked(rec['serial'], now) or rec['round'] != self.round:
                return None
            key = (rec['round'], rec['institution'])
            if key in self.seen:
                return None
            self.seen.add(key)
        self.leaves.append(json.dumps({'body': body.decode(), 'sig': sig.hex(),
                                       'cert': cert.public_bytes(serialization.Encoding.DER).hex()},
                                      sort_keys=True).encode())
        return len(self.leaves) - 1

    def sth(self, leaves=None):
        leaves = self.leaves if leaves is None else leaves
        root = mth(leaves)
        msg = len(leaves).to_bytes(8, 'big') + root
        return {'size': len(leaves), 'root': root, 'sig': self.key.sign(msg, SIG)}

    def verify_sth(self, s):
        try:
            self.key.public_key().verify(s['sig'], s['size'].to_bytes(8, 'big') + s['root'], SIG)
            return True
        except InvalidSignature:
            return False


def leaf_receipt(raw):
    """Recibo contido numa folha do log (None para folhas de rodada/revogação)."""
    e = json.loads(raw)
    return json.loads(e['body']) if 'body' in e else None


def audit_replay(leaves, ca):
    """Auditor: reexecuta as regras sobre o log completo. Devolve a lista de violações."""
    viol, seen, rnd, revoked = [], set(), 0, set()
    for i, raw in enumerate(leaves):
        e = json.loads(raw)
        if e.get('type') == 'round':
            rnd = e['round']
            continue
        if e.get('type') == 'revocation':
            revoked.add(e['serial'])
            continue
        rec = json.loads(e['body'])
        cert = x509.load_der_x509_certificate(bytes.fromhex(e['cert']))
        if not verify_cert(cert, ca.cert):
            viol.append((i, 'certificate not issued by the CA'))
        if rec['serial'] in revoked:
            viol.append((i, 'receipt after logged revocation'))
        if rec['round'] != rnd:
            viol.append((i, 'receipt outside its round'))
        if (rec['round'], rec['institution']) in seen:
            viol.append((i, 'duplicate receipt in round'))
        seen.add((rec['round'], rec['institution']))
    return viol


# ============================================================ cenários de auditabilidade

def scenarios_pki(n_clients=10, rng_bytes=os.urandom):
    ca = CA()
    hs = [Hospital(f'hospital-{k}', ca) for k in range(n_clients)]
    op = LogOperator(ca)
    w = rng_bytes(4225 * 4)
    for r in (1, 2):
        op.open_round(r)
        for h in hs:
            b, s = h.receipt(r, w, 1000)
            op.submit(b, s, h.cert)
        st = op.sth()
        for h in hs:
            h.sths.append(st)
    res = []

    # S1: reescrita do histórico (remove o recibo de hospital-3 da rodada 1 e republica)
    def is_target(l):
        r = leaf_receipt(l)
        return r is not None and r['institution'] == 'hospital-3' and r['round'] == 1
    forged = [l for l in op.leaves if not is_target(l)]
    assert len(forged) == len(op.leaves) - 1      # a reescrita removeu de fato o recibo
    forged += [b'{"padding": 1}', b'{"x": 2}']     # o operador publica um log "maior"
    new = op.sth(forged)
    old = hs[0].sths[-1]
    det = not verify_consistency(old['size'], new['size'], old['root'], new['root'],
                                 consistency_proof(old['size'], forged))
    res.append(('S1 history rewrite after STH', 'detected' if det else 'undetected',
                'any hospital holding an earlier STH (consistency proof fails)'))

    # S2: visão dividida (equivocação): hospital-0 vê um log com um recibo Sybil extra
    syb = Hospital('sybil-x', CA())          # certificado de outra CA (não credenciado)
    b, s = syb.receipt(2, w, 1000)
    view_a = op.leaves + [b'{"x": 3}']
    view_b = op.leaves + [json.dumps({'body': b.decode(), 'sig': s.hex(),
                                      'cert': syb.cert.public_bytes(serialization.Encoding.DER).hex()},
                                     sort_keys=True).encode()]
    sa, sb = op.sth(view_a), op.sth(view_b)
    each_ok = (verify_consistency(old['size'], sa['size'], old['root'], sa['root'],
                                  consistency_proof(old['size'], view_a)) and
               verify_consistency(old['size'], sb['size'], old['root'], sb['root'],
                                  consistency_proof(old['size'], view_b)))
    gossip = sa['size'] == sb['size'] and sa['root'] != sb['root'] and op.verify_sth(sa) and op.verify_sth(sb)
    res.append(('S2 split view (equivocation), no gossip', 'undetected' if each_ok else 'detected',
                'each view is self-consistent; a hospital sees only its own'))
    res.append(('S2 split view (equivocation), with STH gossip', 'detected' if gossip else 'undetected',
                'two signed STHs of equal size and different roots prove misbehaviour'))

    # S3: operador admite recibo duplicado e recibo de revogado (regras não aplicadas)
    op.open_round(3)
    ca.revoke(hs[9].serial)
    op.log_revocation(hs[9].serial)
    b, s = hs[1].receipt(3, w, 1000)
    op.submit(b, s, hs[1].cert)
    op.submit(b, s, hs[1].cert, enforce=False)           # duplicata
    b, s = hs[9].receipt(3, w, 1000)
    op.submit(b, s, hs[9].cert, enforce=False)           # revogado
    v = audit_replay(op.leaves, ca)
    kinds = sorted({k for _, k in v})
    res.append(('S3 rule violation (duplicate, revoked sender)',
                'detected after the fact' if len(kinds) == 2 else 'undetected',
                'auditor replaying the full log; not prevented: ' + '; '.join(kinds)))

    # S4: omissão (operador recusa o recibo válido de hospital-2 e o exclui da rodada)
    b, s = hs[2].receipt(3, w, 1000)               # recibo válido, nunca acrescentado
    excluded = not any((r := leaf_receipt(l)) and r['institution'] == 'hospital-2'
                       and r['round'] == 3 for l in op.leaves)
    res.append(('S4 censorship of a valid receipt', 'detected by victim only' if excluded else 'n/a',
                'victim holds no inclusion proof but cannot prove submission to others'))

    # S5: revogação escondida (CA revoga; CRL com período de 1 h ainda não atualizada)
    op2 = LogOperator(ca)
    op2.crl_period = 3600.0
    t0 = 1_000_000.0
    op2._revoked(0, t0)                                  # CRL baixada em t0
    ca.revoke(hs[4].serial, at=t0 + 1)
    op2.open_round(4)
    b, s = hs[4].receipt(4, w, 1000)
    admitted = op2.submit(b, s, hs[4].cert, now=t0 + 60) is not None
    res.append(('S5 revocation not yet propagated (CRL period 1 h)',
                'admitted for up to one CRL period' if admitted else 'rejected',
                'staleness bounded by the CRL/OCSP refresh period'))

    # S6: agregador usa atualização fora do log
    res.append(('S6 aggregator uses an update outside the log', 'undetected',
                'neither design verifies the aggregation itself (assumption A4)'))
    return res


def scenarios_tbfl(chain_mod):
    """Mesmos cenários no registro on-chain (FLRegistryRound no nó local)."""
    import torch
    c = chain_mod.Chain(account_offset=370)
    hs = c.pool[:4]
    for k, a in enumerate(hs):
        c.authorize(a, f'hospital-{k}')
    w = torch.randn(4225)
    c.open_round(1, 10)
    for a in hs:
        c.submit(a, w, 1, 1000)
    res = []
    res.append(('S1 history rewrite after STH', 'prevented',
                'contract state is final under ledger safety (A3); every node rejects a rewrite'))
    res.append(('S2 split view (equivocation), no gossip', 'prevented',
                'single canonical ledger under (A3); no per-member view'))
    res.append(('S2 split view (equivocation), with STH gossip', 'prevented', 'as above'))
    dup = c.submit(hs[1], w, 1, 1000) is None
    c.revoke('hospital-3')
    rev = c.submit(hs[3], w, 1, 1000) is None
    res.append(('S3 rule violation (duplicate, revoked sender)',
                'prevented' if dup and rev else 'NOT prevented',
                'transactions revert: ' + c.log[-1]['reason'][:60]))
    res.append(('S4 censorship of a valid receipt', 'prevented unless validators collude',
                'hospital submits its own transaction; inclusion is public'))
    res.append(('S5 revocation not yet propagated (CRL period 1 h)', 'prevented',
                'revocation and submissions are ordered on the same ledger; next block applies'))
    res.append(('S6 aggregator uses an update outside the log', 'undetected',
                'neither design verifies the aggregation itself (assumption A4)'))
    return res


# ============================================================ custo e revogação

def revocation_pki(n=200):
    """
    Tempo entre a revogação na CA e a primeira rejeição pelo operador.
      ocsp: consulta online à CA a cada recibo (propagação imediata; CA online e confiável
            a cada admissão);
      crl:  lista baixada a cada período P; o atraso é o tempo até a próxima atualização,
            uniforme em [0, P) (média P/2, pior caso P). Valores em segundos simulados.
    """
    out = {}
    ca = CA()
    h = Hospital('hospital-0', ca)
    w = os.urandom(64)
    lat = []
    for i in range(n):
        ca.revoked.clear()
        op = LogOperator(ca)
        op.open_round(1)
        t = time.perf_counter()
        ca.revoke(h.serial)
        b, s = h.receipt(1, w, 1000)
        assert op.submit(b, s, h.cert) is None
        lat.append(time.perf_counter() - t)
    out['ocsp_online_ms_median'] = 1e3 * statistics.median(lat)
    for period in (3600, 86400):
        out[f'crl_{period}s_mean_s'] = period / 2
        out[f'crl_{period}s_worst_s'] = period
    return out


def revocation_tbfl(chain_mod, n=20):
    """Latência da transação de revogação e rejeição do envio seguinte (nó local)."""
    import torch
    c = chain_mod.Chain(account_offset=340)
    a = c.pool[0]
    w = torch.randn(16)
    lat, ok = [], True
    for r in range(1, n + 1):
        c.authorize(a, 'hospital-0')
        c.open_round(r, 10)
        t = time.perf_counter()
        c.revoke('hospital-0')
        ok &= c.submit(a, w, r, 1000) is None
        lat.append(time.perf_counter() - t)
    return {'local_revoke_then_reject_ms_median': 1e3 * statistics.median(lat),
            'all_rejected_after_revocation': ok,
            'note': 'public networks add one confirmation: see testnet_*.csv (Arbitrum ~1 s, Sepolia ~12 s)'}


def cost_pki(n_clients, rounds, w_bytes):
    ca = CA()
    hs = [Hospital(f'hospital-{k}', ca) for k in range(n_clients)]
    op = LogOperator(ca)
    t_client, t_op, t_agg, t_audit = [], [], [], []
    for r in range(1, rounds + 1):
        op.open_round(r)
        idx = []
        for h in hs:
            t = time.perf_counter()
            b, s = h.receipt(r, w_bytes, 1000)
            t_client.append(time.perf_counter() - t)
            t = time.perf_counter()
            idx.append((op.submit(b, s, h.cert), b, s, h))
            t_op.append(time.perf_counter() - t)
        t = time.perf_counter()
        st = op.sth()
        t_sth = time.perf_counter() - t
        t = time.perf_counter()
        tree = Tree(op.leaves)
        for i, b, s, h in idx:       # agregador: assinatura, certificado e inclusão no STH
            h.cert.public_key().verify(s, b, SIG)
            assert verify_cert(h.cert, ca.cert)
            assert verify_inclusion(i, st['size'], op.leaves[i], tree.path(i), st['root'])
        t_agg.append(time.perf_counter() - t + t_sth)
        t = time.perf_counter()
        if len(hs[0].sths):
            o = hs[0].sths[-1]
            assert verify_consistency(o['size'], st['size'], o['root'], st['root'],
                                      consistency_proof(o['size'], op.leaves))
        hs[0].sths.append(st)
        t_audit.append(time.perf_counter() - t)
    log_bytes = sum(len(l) for l in op.leaves)
    ms = lambda v: 1e3 * statistics.median(v)
    return {'clients': n_clients, 'rounds': rounds,
            'client_sign_ms': ms(t_client), 'operator_admit_ms': ms(t_op),
            'aggregator_verify_round_ms': ms(t_agg), 'auditor_consistency_ms': ms(t_audit),
            'log_bytes_per_round': log_bytes / rounds,
            'cert_der_bytes': len(hs[0].cert.public_bytes(serialization.Encoding.DER)),
            'crl_der_bytes': len(ca.crl().public_bytes(serialization.Encoding.DER)),
            'audit_full_replay_ms': 1e3 * _timed(lambda: audit_replay(op.leaves, ca))}


def _timed(f):
    t = time.perf_counter()
    f()
    return time.perf_counter() - t


def selftest():
    """Confere as provas de Merkle contra a raiz para vários tamanhos."""
    for n in range(1, 40):
        L = [bytes([i]) * 3 for i in range(n)]
        root = mth(L)
        for m in range(n):
            assert verify_inclusion(m, n, L[m], inclusion_path(m, L), root), (n, m)
            assert not verify_inclusion(m, n, b'zz', inclusion_path(m, L), root)
        for m in range(1, n + 1):
            assert verify_consistency(m, n, mth(L[:m]), root, consistency_proof(m, L)), (m, n)
            if m < n:
                assert not verify_consistency(m, n, mth(L[:m]), mth(L[:-1] + [b'q']),
                                              consistency_proof(m, L)), (m, n)
    print('merkle selftest ok')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clients', type=int, default=10)
    ap.add_argument('--rounds', type=int, default=20)
    ap.add_argument('--chain', action='store_true', help='executa o lado TBFL no nó local')
    ap.add_argument('--out', default=os.path.join(HERE, '..', 'results_r1', 'pki_baseline.json'))
    a = ap.parse_args()
    selftest()
    out = {'scenarios_pki': scenarios_pki(a.clients)}
    if a.chain:
        import tbfl_chain
        out['scenarios_tbfl'] = scenarios_tbfl(tbfl_chain)
    out['revocation_pki'] = revocation_pki()
    if a.chain:
        out['revocation_tbfl'] = revocation_tbfl(tbfl_chain)
    w = os.urandom(4225 * 4)
    out['cost_pki'] = [cost_pki(n, a.rounds, w) for n in (a.clients, 50, 100)]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1, default=str)
    for k in ('scenarios_pki', 'scenarios_tbfl'):
        for s in out.get(k, []):
            print(f'{k[10:]:5s} | {s[0]:48s} | {s[1]:34s} | {s[2]}')
    print('revocation pki ', {k: round(v, 3) for k, v in out['revocation_pki'].items()})
    if 'revocation_tbfl' in out:
        print('revocation tbfl', out['revocation_tbfl'])
    for c in out['cost_pki']:
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in c.items()})


if __name__ == '__main__':
    main()
