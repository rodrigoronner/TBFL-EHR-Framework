"""
Benchmark do FLRegistryRound (revisão R1) em testnets públicas (Sepolia, Arbitrum Sepolia).

Mede inclusão em bloco, preço do gas, tempo de rodada com envios simultâneos e latência de
revogação, e repete na rede pública todos os casos de ataque das Proposições 1 e 2:
credencial forjada, de outro sujeito, expirada, reenviada (nonce consumido), endereço já
vinculado a outra instituição, envio Sybil, envio fora de rodada, duplicata na rodada,
replay entre rodadas, envio atrasado, envio após revogação, reenvio da credencial antiga
após revogação, rotação de chave (endereço antigo perde acesso) e recredenciamento.

No Arbitrum, block.number dentro do contrato devolve o número do bloco L1 (Ethereum);
o prazo das rodadas é calculado a partir de `l1BlockNumber`, e o gasUsedForL1 dos recibos
é registrado.

A chave da conta financiadora vem de TBFL_TESTNET_KEY ou de ~/tbfl_work/testnet_key e nunca
é gravada no repositório.

  python testnet_bench_r1.py --network arbsepolia --workers 5 --rounds 10
  python testnet_bench_r1.py --network sepolia --workers 5 --rounds 10
"""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
from eth_account import Account
from web3 import Web3

from testnet_bench import NETWORKS, EXPLORER, load_key, derived, Net, tx

HERE = os.path.dirname(os.path.abspath(__file__))
L1_BLOCK_S = 12


def inst(name):
    return Web3.keccak(text=f'did:web:{name}')


def commitment(r, addr, n, w):
    m = hashlib.sha256()
    m.update(int(r).to_bytes(8, 'big'))
    m.update(bytes.fromhex(addr[2:]))
    m.update(int(n).to_bytes(8, 'big'))
    m.update(w)
    return m.digest()


class RNet(Net):
    """Net com registro do gas de L1 (Arbitrum) e do número de bloco visto pelo contrato."""

    def wait(self, h, t0, op, contract, round_idx=None):
        rcpt = super().wait(h, t0, op, contract, round_idx)
        l1 = rcpt.get('gasUsedForL1')
        self.log[-1]['gas_l1'] = int(l1, 16) if isinstance(l1, str) else (l1 or 0)
        return rcpt

    def sync_to(self, block_number, timeout=120):
        """Espera o RPC (possivelmente balanceado entre nós) mostrar `block_number`."""
        t = time.time()
        while self.w3.eth.block_number < block_number and time.time() - t < timeout:
            time.sleep(1)

    def send_retry(self, acct, txd, tries=8, pause=3):
        """Envio de uma transação que deve ser aceita: refaz a estimativa se um nó atrasado
        do RPC público reverter; registra os motivos e falha alto se persistir."""
        reasons = []
        for _ in range(tries):
            h, t0 = self.send(acct, txd)
            if h is not None:
                if reasons:
                    self.log.append({'op': 'estimate_retry', 'accepted': True, 'gas': 0,
                                     'reason': ' | '.join(reasons), 'contract': '', 'round': None})
                return h, t0
            reasons.append(t0)
            time.sleep(pause)
        raise RuntimeError(f'envio honesto rejeitado {tries} vezes: {reasons[-1]}')

    def contract_block(self):
        b = self.w3.eth.get_block('latest')
        l1 = b.get('l1BlockNumber')
        if l1 is not None:
            return int(l1, 16) if isinstance(l1, str) else int(l1)
        return b['number']

    def blocks_for(self, seconds):
        """Número de blocos (na escala de block.number do contrato) para `seconds`."""
        return max(2, int(np.ceil(seconds / L1_BLOCK_S)))


def sign_vc(net, contract, signer, institution, subject, expires_at, nonce):
    typed = {
        'types': {
            'EIP712Domain': [{'name': 'name', 'type': 'string'},
                             {'name': 'version', 'type': 'string'},
                             {'name': 'chainId', 'type': 'uint256'},
                             {'name': 'verifyingContract', 'type': 'address'}],
            'HospitalCredential': [{'name': 'institution', 'type': 'bytes32'},
                                   {'name': 'subject', 'type': 'address'},
                                   {'name': 'expiresAt', 'type': 'uint64'},
                                   {'name': 'nonce', 'type': 'uint64'}]},
        'primaryType': 'HospitalCredential',
        'domain': {'name': 'TBFL-FLRegistryRound', 'version': '1', 'chainId': net.chain_id,
                   'verifyingContract': contract.address},
        'message': {'institution': institution, 'subject': subject, 'expiresAt': expires_at,
                    'nonce': nonce}}
    return Account.sign_typed_data(signer.key, full_message=typed).signature


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--network', choices=list(NETWORKS), required=True)
    ap.add_argument('--rpc', default=None)
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--rounds', type=int, default=10)
    ap.add_argument('--round_window_s', type=float, default=180,
                    help='prazo de cada rodada, em segundos (convertido em blocos)')
    ap.add_argument('--fund_eth', type=float, default=0.002)
    ap.add_argument('--out', default=os.path.join(HERE, '..', 'results_r1'))
    a = ap.parse_args()

    net = RNet(a.rpc or NETWORKS[a.network])
    issuer = load_key()
    workers = [derived(issuer, f'worker{i}') for i in range(a.workers)]
    attacker = derived(issuer, 'attacker')
    rotated = derived(issuer, 'worker0-rotated')
    bal = net.w3.eth.get_balance(issuer.address) / 1e18
    print(f'{a.network} (chainId {net.chain_id}); emissor {issuer.address}: {bal:.4f} ETH', flush=True)
    for acct in workers + [attacker, rotated]:
        need = Web3.to_wei(a.fund_eth, 'ether') - net.w3.eth.get_balance(acct.address)
        if need > Web3.to_wei(a.fund_eth / 4, 'ether'):
            net.run(issuer, {'to': acct.address, 'value': need}, 'fund', '-')

    name = 'FLRegistryRound'
    reg = net.deploy(issuer, name, (issuer.address,))
    print(f'  contrato: {reg.address}', flush=True)
    run = lambda acct, fn, op, r=None: net.run(acct, tx(fn, acct), op, name, r)
    ids = {wk.address: inst(f'hospital-{i}') for i, wk in enumerate(workers)}
    exp = net.w3.eth.get_block('latest')['timestamp'] + 365 * 24 * 3600
    nonce = {i: 0 for i in ids.values()}

    def issue(subject, institution, relayer, op='authorize'):
        n = nonce[institution] + 1
        sig = sign_vc(net, reg, issuer, institution, subject.address, exp, n)
        rc = run(relayer, reg.functions.authorize(institution, subject.address, exp, n, sig), op)
        if rc is not None and rc.status == 1:
            nonce[institution] = n
        return rc, sig, n

    # ---------------- credenciamento e ataques de G2
    vcs = {}
    for wk in workers:
        _, vcs[wk.address], _ = issue(wk, ids[wk.address], wk)
    w0 = workers[0]
    i_atk = inst('sybil-x')
    run(attacker, reg.functions.authorize(i_atk, attacker.address, exp, 1,
                                          sign_vc(net, reg, attacker, i_atk, attacker.address, exp, 1)),
        'forged_vc')
    run(attacker, reg.functions.authorize(ids[w0.address], attacker.address, exp, 1, vcs[w0.address]),
        'replayed_vc_other_subject')
    now = net.w3.eth.get_block('latest')['timestamp']
    run(attacker, reg.functions.authorize(i_atk, attacker.address, now - 1, 1,
                                          sign_vc(net, reg, issuer, i_atk, attacker.address, now - 1, 1)),
        'expired_vc')
    run(attacker, reg.functions.authorize(ids[w0.address], w0.address, exp, 1, vcs[w0.address]),
        'replayed_vc_same_nonce')
    other = inst('hospital-other')
    run(attacker, reg.functions.authorize(other, w0.address, exp, 1,
                                          sign_vc(net, reg, issuer, other, w0.address, exp, 1)),
        'subject_bound_to_other_institution')
    run(attacker, reg.functions.submitUpdate(1, b'\x11' * 32), 'sybil_submit_no_round')

    # ---------------- rodadas
    rng = np.random.default_rng(0)
    per_round = []
    n_k = 1000
    for r in range(1, a.rounds + 1):
        deadline = net.contract_block() + net.blocks_for(a.round_window_s)
        rc_open = run(issuer, reg.functions.openRound(r, deadline), 'open_round', r)
        if rc_open is None or rc_open.status != 1:
            raise RuntimeError(f'a rodada {r} não abriu')
        net.sync_to(rc_open.blockNumber)
        sent = []
        for wk in workers:
            w = rng.standard_normal(4225).astype(np.float32).tobytes()
            h, t0 = net.send_retry(wk, tx(reg.functions.submitUpdate(r, commitment(r, wk.address, n_k, w)), wk))
            sent.append((h, t0, wk, w))
        t_start = min(t0 for _, t0, _, _ in sent if not isinstance(t0, str))
        ok_g4 = 0
        for h, t0, wk, w in sent:
            rc = net.wait(h, t0, 'submit', name, r)
            ev = reg.events.UpdateCommitted().process_receipt(rc)
            ok_g4 += int(len(ev) == 1 and ev[0]['args']['round'] == r
                         and ev[0]['args']['sender'] == wk.address
                         and ev[0]['args']['commitment'] == commitment(r, wk.address, n_k, w))
        per_round.append({'contract': name, 'round': r, 'round_time_s': time.time() - t_start,
                          'g4_verified': ok_g4, 'workers': len(workers)})
        print(f'  rodada {r}: {per_round[-1]["round_time_s"]:.1f} s, G4 {ok_g4}/{len(workers)}', flush=True)
        run(attacker, reg.functions.submitUpdate(r, b'\x22' * 32), 'sybil_submit', r)
        if r == 1:
            run(w0, reg.functions.submitUpdate(r, b'\x33' * 32), 'duplicate_same_round', r)
        if r == 2:
            run(w0, reg.functions.submitUpdate(1, b'\x44' * 32), 'replay_past_round', r)
            run(w0, reg.functions.submitUpdate(3, b'\x44' * 32), 'submit_future_round', r)

    # ---------------- envio atrasado: rodada com prazo curto
    r = a.rounds + 1
    # O prazo curto precisa ainda estar no futuro quando a abertura for incluída (no Sepolia,
    # a inclusão pode levar vários blocos); amplia a folga até a abertura ser aceita
    for margin in (3, 6, 12):
        deadline = net.contract_block() + margin
        rc = run(issuer, reg.functions.openRound(r, deadline), 'open_round_short', r)
        if rc is not None and rc.status == 1:
            break
    else:
        raise RuntimeError('não foi possível abrir a rodada de prazo curto')
    t_wait = time.time()
    while net.contract_block() <= deadline and time.time() - t_wait < 600:
        if net.chain_id == 31337:          # nó Hardhat local só mina quando há transação
            net.w3.provider.make_request('evm_mine', [])
        time.sleep(1 if net.chain_id == 31337 else 3)
    run(workers[1], reg.functions.submitUpdate(r, b'\x55' * 32), 'late_commitment', r)

    # ---------------- revogação, replay da credencial antiga e recredenciamento
    r += 1
    rc = run(issuer, reg.functions.openRound(r, net.contract_block() + net.blocks_for(a.round_window_s)),
             'open_round', r)
    if rc is None or rc.status != 1:
        raise RuntimeError('a rodada de revogação não abriu')
    net.sync_to(rc.blockNumber)
    wl = workers[-1]
    rc = run(issuer, reg.functions.revoke(ids[wl.address]), 'revoke', r)
    nonce[ids[wl.address]] += 1
    run(wl, reg.functions.submitUpdate(r, b'\x66' * 32), 'submit_after_revocation', r)
    run(attacker, reg.functions.authorize(ids[wl.address], wl.address, exp, 1, vcs[wl.address]),
        'replayed_vc_after_revocation')
    issue(wl, ids[wl.address], wl, 'reissued_vc_after_revocation')
    run(wl, reg.functions.submitUpdate(r, b'\x77' * 32), 'submit_after_reissue', r)

    # ---------------- rotação de chave do hospital 0
    issue(rotated, ids[w0.address], rotated, 'rotate_key')
    run(w0, reg.functions.submitUpdate(r, b'\x88' * 32), 'old_key_after_rotation', r)
    run(rotated, reg.functions.submitUpdate(r, b'\x99' * 32), 'new_key_after_rotation', r)

    os.makedirs(a.out, exist_ok=True)
    df = pd.DataFrame(net.log)
    df.to_csv(os.path.join(a.out, f'testnet_r1_{a.network}.csv'), index=False)
    pd.DataFrame(per_round).to_csv(os.path.join(a.out, f'testnet_r1_{a.network}_rounds.csv'), index=False)
    meta = {'network': a.network, 'chain_id': net.chain_id, 'explorer': EXPLORER[a.network],
            'issuer': issuer.address, 'workers': [w.address for w in workers],
            'attacker': attacker.address, 'rotated_key': rotated.address, name: reg.address,
            'round_window_s': a.round_window_s, 'date': time.strftime('%Y-%m-%d %H:%M %Z')}
    json.dump(meta, open(os.path.join(a.out, f'testnet_r1_{a.network}_meta.json'), 'w'), indent=1)
    summ = df.groupby(['op']).agg(n=('gas', 'size'), accepted=('accepted', 'sum'),
                                  gas_median=('gas', 'median'), gas_l1=('gas_l1', 'median'),
                                  latency_s=('latency_s', 'median'), gwei=('gas_price_gwei', 'median'))
    print(summ.to_string())
    print(pd.DataFrame(per_round).round_time_s.describe().to_string())


if __name__ == '__main__':
    main()
