"""
Benchmark de escalabilidade do FLRegistryRound (revisão R1, D11): 10, 20, 50 e 100 clientes
enviando compromissos ao mesmo tempo, em dois modos de produção de blocos no nó Hardhat:

  automine  um bloco por transação (como na grade de FL);
  interval  blocos a cada --block_ms (padrão 1000 ms), com várias transações por bloco,
            mais próximo de um rollup.

Por rodada: abertura, envio simultâneo por todos os clientes (uma thread por cliente),
espera de todos os recibos, mais uma tentativa Sybil e uma duplicata. Registra gas por
operação, tempo de rodada e transações por bloco.

Requer um nó Hardhat exclusivo (sem a grade rodando) com pelo menos max(N)+3 contas.

  python bench_registry_r1.py --clients 10 20 50 100 --rounds 20
"""
import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from web3 import Web3

HERE = os.path.dirname(os.path.abspath(__file__))


def inst(k):
    return Web3.keccak(text=f'did:web:hospital-{k}')


def sign(w3, contract, issuer, institution, subject, exp, nonce):
    typed = {
        'types': {'EIP712Domain': [{'name': 'name', 'type': 'string'}, {'name': 'version', 'type': 'string'},
                                   {'name': 'chainId', 'type': 'uint256'},
                                   {'name': 'verifyingContract', 'type': 'address'}],
                  'HospitalCredential': [{'name': 'institution', 'type': 'bytes32'},
                                         {'name': 'subject', 'type': 'address'},
                                         {'name': 'expiresAt', 'type': 'uint64'},
                                         {'name': 'nonce', 'type': 'uint64'}]},
        'primaryType': 'HospitalCredential',
        'domain': {'name': 'TBFL-FLRegistryRound', 'version': '1', 'chainId': w3.eth.chain_id,
                   'verifyingContract': contract.address},
        'message': {'institution': '0x' + institution.hex().removeprefix('0x'), 'subject': subject,
                    'expiresAt': exp, 'nonce': nonce}}
    r = w3.provider.make_request('eth_signTypedData_v4', [issuer, json.dumps(typed)])
    return bytes.fromhex(r['result'][2:])


def run(w3, n_clients, rounds, mode, block_ms, rng):
    art = json.load(open(os.path.join(HERE, 'FLRegistryRound.json')))
    acc = w3.eth.accounts
    issuer, clients, sybil = acc[0], acc[1:n_clients + 1], acc[n_clients + 1]
    w3.provider.make_request('evm_setAutomine', [True])
    f = w3.eth.contract(abi=art['abi'], bytecode=art['bytecode'])
    rc = w3.eth.wait_for_transaction_receipt(f.constructor(issuer).transact({'from': issuer}))
    c = w3.eth.contract(address=rc.contractAddress, abi=art['abi'])
    log = [{'clients': n_clients, 'mode': mode, 'op': 'deploy', 'gas': rc.gasUsed, 'accepted': True}]
    exp = w3.eth.get_block('latest').timestamp + 365 * 24 * 3600
    for k, a in enumerate(clients):
        sig = sign(w3, c, issuer, inst(k), a, exp, 1)
        rc = w3.eth.wait_for_transaction_receipt(c.functions.authorize(inst(k), a, exp, 1, sig).transact({'from': a}))
        log.append({'clients': n_clients, 'mode': mode, 'op': 'authorize', 'gas': rc.gasUsed, 'accepted': rc.status == 1})
    if mode == 'interval':
        w3.provider.make_request('evm_setAutomine', [False])
        w3.provider.make_request('evm_setIntervalMining', [block_ms])
    per_round = []

    def submit(args):
        a, r, h = args
        t0 = time.perf_counter()
        txh = c.functions.submitUpdate(r, h).transact({'from': a, 'gas': 200000})
        rc = w3.eth.wait_for_transaction_receipt(txh, poll_latency=0.05)
        return rc, time.perf_counter() - t0

    with ThreadPoolExecutor(n_clients) as ex:
        for r in range(1, rounds + 1):
            t0 = time.perf_counter()
            rc = w3.eth.wait_for_transaction_receipt(
                c.functions.openRound(r, w3.eth.block_number + 10_000).transact({'from': issuer}), poll_latency=0.05)
            log.append({'clients': n_clients, 'mode': mode, 'op': 'open_round', 'gas': rc.gasUsed, 'accepted': True})
            t1 = time.perf_counter()
            hs = [(a, r, hashlib.sha256(rng.bytes(32)).digest()) for a in clients]
            res = list(ex.map(submit, hs))
            t_round = time.perf_counter() - t1
            blocks = {rc.blockNumber for rc, _ in res}
            ok = sum(rc.status == 1 for rc, _ in res)
            for rc, dt in res:
                log.append({'clients': n_clients, 'mode': mode, 'op': 'submit', 'gas': rc.gasUsed,
                            'accepted': rc.status == 1, 'latency_s': dt})
            # Sybil e duplicata: devem reverter (estimativa de gas falha, nada é minerado)
            for op, a, h in [('sybil_submit', sybil, b'\x01' * 32), ('duplicate', clients[0], b'\x02' * 32)]:
                try:
                    c.functions.submitUpdate(r, h).estimate_gas({'from': a})
                    rejected = False
                except Exception:
                    rejected = True
                log.append({'clients': n_clients, 'mode': mode, 'op': op, 'gas': 0, 'accepted': not rejected})
            per_round.append({'clients': n_clients, 'mode': mode, 'round': r, 'admitted': ok,
                              'round_time_s': t_round, 'open_time_s': t1 - t0, 'blocks_used': len(blocks),
                              'admitted_count_onchain': c.functions.admittedCount(r).call()})
    w3.provider.make_request('evm_setIntervalMining', [0])
    w3.provider.make_request('evm_setAutomine', [True])
    return log, per_round


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clients', type=int, nargs='+', default=[10, 20, 50, 100])
    ap.add_argument('--rounds', type=int, default=20)
    ap.add_argument('--block_ms', type=int, default=1000)
    ap.add_argument('--rpc', default='http://127.0.0.1:8545')
    ap.add_argument('--out', default=os.path.join(HERE, '..', 'results_r1'))
    a = ap.parse_args()
    w3 = Web3(Web3.HTTPProvider(a.rpc, request_kwargs={'timeout': 120}))
    if len(w3.eth.accounts) < max(a.clients) + 3:
        raise SystemExit(f'o nó precisa de pelo menos {max(a.clients) + 3} contas')
    rng = np.random.default_rng(0)
    logs, rounds = [], []
    for mode in ['automine', 'interval']:
        for n in a.clients:
            l, r = run(w3, n, a.rounds, mode, a.block_ms, rng)
            logs += l
            rounds += r
            d = pd.DataFrame(r)
            print(f'{mode:8s} N={n:3d}: rodada {d.round_time_s.median():.2f} s (mediana), '
                  f'admitidos {d.admitted.min()}/{n}, blocos/rodada {d.blocks_used.median():.0f}', flush=True)
    os.makedirs(a.out, exist_ok=True)
    L, Rd = pd.DataFrame(logs), pd.DataFrame(rounds)
    L.to_csv(os.path.join(a.out, 'bench_registry_r1.csv'), index=False)
    Rd.to_csv(os.path.join(a.out, 'bench_registry_r1_rounds.csv'), index=False)
    summ = L.groupby(['mode', 'clients', 'op']).agg(n=('gas', 'size'), accepted=('accepted', 'sum'),
                                                    gas_median=('gas', 'median'))
    print(summ.to_string())


if __name__ == '__main__':
    main()
