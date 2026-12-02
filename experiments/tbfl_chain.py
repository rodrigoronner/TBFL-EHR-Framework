"""
Camada de coordenação (revisão R1): implanta o FLRegistryRound em um nó Hardhat local
e registra gas e latência reais de cada transação.

Diferenças em relação à v2 (FLRegistry, allowlist):
  - credencial EIP-712 assinada pelo Issuer, vinculada a um identificador de instituição,
    com nonce por instituição (sem dependência do relógio do Issuer);
  - rodadas abertas pelo coordenador, com prazo em blocos; no máximo um compromisso
    por (rodada, instituição); replay entre rodadas e envio atrasado revertem;
  - compromisso h = SHA-256(rodada || remetente || n_k || w), que vincula também o
    tamanho de amostra declarado usado na ponderação.
"""
import hashlib
import json
import os
import time

from web3 import Web3

ABI_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'FLRegistryRound.json')
CRED_LIFETIME = 365 * 24 * 3600


def institution_id(name):
    """Identificador on-chain da instituição: keccak256 do DID (did:web)."""
    return Web3.keccak(text=f'did:web:{name}')


def commitment(round_idx, sender, n_k, flat_weights):
    """h = SHA-256(rodada [8 B] || remetente [20 B] || n_k [8 B] || parâmetros float32)."""
    m = hashlib.sha256()
    m.update(int(round_idx).to_bytes(8, 'big'))
    m.update(bytes.fromhex(sender[2:]))
    m.update(int(n_k).to_bytes(8, 'big'))
    m.update(flat_weights.numpy().tobytes())
    return m.digest()


class Chain:
    def __init__(self, account_offset=0, rpc_url='http://127.0.0.1:8545', round_window=10**6):
        self.w3 = Web3(Web3.HTTPProvider(rpc_url))
        if not self.w3.is_connected():
            raise RuntimeError("Nó Hardhat indisponível em " + rpc_url)
        art = json.load(open(ABI_PATH))
        accts = self.w3.eth.accounts
        # Cada processo usa um bloco próprio de contas para evitar conflito de nonce.
        # O Issuer também atua como coordenador de rodadas nesta simulação (papéis separáveis).
        self.issuer = accts[account_offset]
        self.coordinator = self.issuer
        self.pool = accts[account_offset + 1:]
        factory = self.w3.eth.contract(abi=art['abi'], bytecode=art['bytecode'])
        tx = factory.constructor(self.coordinator).transact({'from': self.issuer})
        rcpt = self.w3.eth.wait_for_transaction_receipt(tx)
        self.contract = self.w3.eth.contract(address=rcpt.contractAddress, abi=art['abi'])
        self.deploy_gas = rcpt.gasUsed
        # Prazo da rodada em blocos. Na simulação, vários processos compartilham o mesmo nó e
        # cada transação mina um bloco, então o prazo é folgado e a rodada termina, na prática,
        # quando o coordenador abre a seguinte; a rejeição de envios atrasados é testada em
        # test/FLRegistryRound.test.js e em bench_registry.py. Em implantação real, o prazo
        # é dimensionado pelo tempo de treino local esperado.
        self.round_window = round_window
        self.nonce = {}                    # instituição -> último nonce emitido
        self.log = []                      # um registro por tentativa de transação

    # ------------------------------------------------------------ transações
    def _send(self, fn, sender, kind, round_idx):
        """Envia a transação; devolve o recibo se ela foi incluída sem revert, senão None."""
        t0 = time.perf_counter()
        try:
            tx = fn.transact({'from': sender})
            rcpt = self.w3.eth.wait_for_transaction_receipt(tx)
            ok, gas, reason = rcpt.status == 1, rcpt.gasUsed, ''
        except Exception as e:
            # Revert detectado na estimativa de gas: a transação não é minerada
            rcpt, ok, gas, reason = None, False, 0, str(e)[:160]
        dt = time.perf_counter() - t0
        self.log.append({'round': round_idx, 'kind': kind, 'sender': sender,
                         'accepted': ok, 'gas': gas, 'latency_s': dt, 'reason': reason})
        return rcpt if ok else None

    def _sign(self, signer, inst, subject, expires_at, nonce):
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
            'domain': {'name': 'TBFL-FLRegistryRound', 'version': '1',
                       'chainId': self.w3.eth.chain_id,
                       'verifyingContract': self.contract.address},
            'message': {'institution': '0x' + inst.hex().removeprefix('0x'), 'subject': subject,
                        'expiresAt': expires_at, 'nonce': nonce}}
        r = self.w3.provider.make_request('eth_signTypedData_v4', [signer, json.dumps(typed)])
        return bytes.fromhex(r['result'][2:])

    def _expiry(self):
        return self.w3.eth.get_block('latest').timestamp + CRED_LIFETIME

    # ------------------------------------------------------------ credenciais
    def authorize(self, worker, name, round_idx=0):
        """O Issuer assina a VC da instituição `name` para `worker`; o próprio hospital a retransmite."""
        inst = institution_id(name)
        nonce = self.nonce.get(inst, 0) + 1
        exp = self._expiry()
        sig = self._sign(self.issuer, inst, worker, exp, nonce)
        rcpt = self._send(self.contract.functions.authorize(inst, worker, exp, nonce, sig),
                          worker, 'authorize', round_idx)
        if rcpt is not None:
            self.nonce[inst] = nonce
        return rcpt

    def self_authorize(self, worker, name, round_idx=0):
        """Tentativa de um Sybil de se credenciar com uma VC que ele mesmo assinou (forjada)."""
        inst = institution_id(name)
        exp = self._expiry()
        sig = self._sign(worker, inst, worker, exp, 1)
        return self._send(self.contract.functions.authorize(inst, worker, exp, 1, sig),
                          worker, 'sybil_authorize', round_idx)

    def revoke(self, name, round_idx=0):
        inst = institution_id(name)
        rcpt = self._send(self.contract.functions.revoke(inst), self.issuer, 'revoke', round_idx)
        if rcpt is not None:
            self.nonce[inst] = self.nonce.get(inst, 0) + 1
        return rcpt

    # ------------------------------------------------------------ rodadas
    def open_round(self, round_idx, expected_tx=0):
        """Coordenador abre a rodada com prazo em blocos (folga para todas as transações esperadas)."""
        window = self.round_window or (2 * expected_tx + 10)
        deadline = self.w3.eth.block_number + window
        return self._send(self.contract.functions.openRound(round_idx, deadline),
                          self.coordinator, 'open_round', round_idx)

    def submit(self, worker, flat_weights, round_idx, n_k, kind='submit'):
        """Lado do cliente: registra o compromisso da atualização. Devolve o recibo ou None."""
        h = commitment(round_idx, worker, n_k, flat_weights)
        return self._send(self.contract.functions.submitUpdate(round_idx, h),
                          worker, kind, round_idx)

    def verify(self, rcpt, sender, flat_weights, round_idx, n_k):
        """
        Lado do agregador (G4): lê o compromisso admitido no evento UpdateCommitted do recibo,
        confere rodada e remetente e compara com o SHA-256 recalculado a partir da atualização
        e do n_k recebidos pelo canal off-chain. Atualizações sem compromisso correspondente
        são descartadas.
        """
        if rcpt is None or rcpt['from'] != sender:
            return False
        ev = self.contract.events.UpdateCommitted().process_receipt(rcpt)
        return (len(ev) == 1 and ev[0]['args']['round'] == round_idx
                and ev[0]['args']['sender'] == sender
                and ev[0]['args']['commitment'] == commitment(round_idx, sender, n_k, flat_weights))
