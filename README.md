# TBFL-EHR: Trustworthy Blockchain-based Federated Learning for Electronic Health Records

This repository holds the code, smart contracts and experiment logs for *"Trustworthy Blockchain-based Federated Learning for Electronic Health Records: Identity-Gated Participation against Sybil Attacks"* (Tertulino, Almeida and Alencar, IFRN; arXiv:2602.02629).

In TBFL, a hospital may contribute model updates to a federation only if it holds a credential issued by an accountable authority. The admission check runs in a smart-contract registry on an Ethereum-compatible ledger, before any update reaches the aggregator. The experiments compare this identity gate with unprotected FedAvg and with the Byzantine-robust aggregators coordinate-wise Median, Trimmed Mean and Krum, under coordinated Sybil attacks on MIMIC-IV in-hospital mortality prediction with 10 non-IID clients.

> **Version 3.0 (PPNA revision 1).** The revised manuscript uses the round-bound registry `FLRegistryRound`, a patient-level partition, FedAvg weights before resampling, five seeds in every condition, matched-budget baselines, calibration, insider-weight and ALIE/IPM experiments, a 10–100-client registry benchmark and a PKI/append-only-log baseline. Its runs are in `results_r1/` and its figures come from `experiments/make_figures_r1.py`. `results/` and `make_figures.py` reproduce the first PPNA submission (v2.1).
>
> **Version note.** Tag `v1.0-jsupercomputing` marks the code that accompanied the first manuscript version and arXiv:2602.02629v1. Several results reported in that version were produced by illustrative scripts rather than recorded runs. They are superseded by the experiments in `experiments/` and `results/`. Patient-level files derived from MIMIC-IV have been removed from the entire git history.

## In plain language

**The problem.** Hospitals hold large amounts of patient data that could help train computer programs to, for example, predict which inpatients are at the highest risk of dying. That data cannot leave the hospital, for reasons of privacy and law. A technique called **federated learning** gets around this. Each hospital trains the program on its own data, in-house, and sends out only what the program learned, never the patient records. A coordinator combines everyone's contributions into a program better than any single hospital could build alone. Think of a cake recipe improved as a group: each cook tries the recipe in their own kitchen and sends back only suggested adjustments, without revealing what is in their pantry.

**The threat.** The coordinator counts each contribution as a "vote". An impostor can pose as many hospitals at once by creating dozens of fake accounts. With more fake accounts than there are real hospitals, the impostor wins the "vote" and spoils the program: the model starts getting wrong precisely the predictions that matter. This is called a **Sybil attack** (the name comes from a book about a woman with multiple personalities).

**What existing defences do.** Traditional defences try to spot "unusual" contributions and discard them. They work well while impostors are a minority. Once impostors become the majority, the honest hospital is the one that looks unusual, and the defence throws away the wrong contributions.

**Our proposal.** Instead of guessing who is an impostor from what they send, we check **who they are** before letting them take part. Hospitals are institutions licensed by the government. So a trusted authority issues each real hospital a kind of **digital ID card** that cannot be forged. A public, tamper-proof system (a *blockchain*, the technology behind cryptocurrencies) acts as a **doorkeeper**: it accepts contributions only from those who present a valid ID. It is like a residential building that, instead of watching how each visitor behaves, simply does not let in anyone who is not on the residents' list.

**What we found.** We tested everything on real, anonymised data from more than half a million hospital admissions in the United States, simulating ten hospitals.

- With impostors in the majority, traditional defences failed, and the program became no better than a random guess, or worse.
- With the doorkeeper, no impostor got in, even when impostors made up 60% of the participants, and the program kept the quality it had with no attack.
- The doorkeeper does not solve everything: if a **real** hospital decides to sabotage the training, it holds a valid ID and gets in. The best solution is therefore to **combine** both. The doorkeeper keeps the impostors out, and a traditional defence handles a legitimate hospital that misbehaves. Together, they withstood both kinds of attack.
- The cost of using the blockchain is small: it adds about 1% to training time. On the main, best-known network the fees would be expensive, but on cheaper networks built for this purpose they come to cents per training round.

**In one sentence:** when the participants are known institutions, such as hospitals, checking the identity of whoever comes in works better than trying to catch impostors by what they do, and the best protection uses both together.

## Repository layout

```
contracts/      Solidity registries
  FLRegistryRound.sol     round-bound registry used in v3.0: EIP-712 credentials keyed by institution,
                          nonces, one active address per institution, one commitment per (round, institution)
  FLRegistry.sol          minimal issuer-controlled allowlist (FL experiments of v2.x)
  FLRegistryEvents.sol    same allowlist with indexed audit events
  FLRegistryZK.sol        EIP-712 signed credentials verified on-chain (expiry, revocation)
                          + Groth16 Merkle-membership path for anonymous submission
  MerkleMembershipVerifier.sol   snarkJS-generated verifier (GPL-3.0)
circuits/, zk/, scripts/zk/      Circom circuit and Groth16 toolchain (npm run zk:setup)
src/            DID/VC/ZK demo (did:ethr identities, EIP-712 credential issuance)
sql/            cohort definition used to build the dataset from MIMIC-IV
data/           empty: MIMIC-IV files are generated locally, never versioned
experiments/    federated learning, attacks, baselines, gas benchmark, figures
results_r1/     v3.0 runs: per-round metrics, calibration, every on-chain transaction, benchmarks,
                testnet logs, PKI baseline, report_r1.json (all numbers in the revised paper)
results/        v2.x runs (first PPNA submission)
figures/        figures generated from results/
```

## Reproducing the experiments

**Requirements:**
- Python 3.13
- Node 22
- credentialed access to MIMIC-IV v3.1 loaded in PostgreSQL

**Steps:**

1. Install the dependencies.

   ```bash
   python -m venv venv && source venv/bin/activate
   pip install -r requirements.txt
   npm install
   ```

2. Build the dataset. See [data/README.md](data/README.md): run `sql/mortalidade_features.sql` and export the two CSV files into `data/`.

3. Start a local chain (200 accounts) in a separate terminal.

   ```bash
   npx hardhat node
   ```

4. Run the experiments. The main grid is 68 runs (about 6 hours on a 10-core CPU) and the extra grid is 48 runs (about 5 hours).

   ```bash
   cd experiments
   python run_all.py                         # Exp. 1 (no attack) + Exp. 2 (Sybil grid)
   python run_all.py extra                   # Exp. 3: FoolsGold, adaptive Sybils, robust rules without attack
   python run_baselines.py --all             # centralized, local-only, patient-level split
   python bench_registry.py                  # gas/attack benchmark of the three registries
   python make_figures.py                    # figures/ + figures/report.json
   ```

   For v3.0 (revised manuscript), start the node with 400 accounts and run the resumable grid instead (475 jobs, about 34 h with 10 workers):

   ```bash
   bash run_r1.sh                            # grid -> results_r1/ (skips finished runs)
   python bench_registry_r1.py               # 10-100 concurrent clients
   python pki_baseline.py --chain            # PKI + append-only log vs. registry
   python analyze_r1.py                      # results_r1/report_r1.json (paired 95% CIs)
   python make_figures_r1.py                 # figures used in the revised paper
   ```

A single run looks like this:

```bash
python run_experiment.py --agg tbfl --sybils 5 --seed 0 --rounds 50
# --agg {tbfl, fedavg, median, trimmed, krum, foolsgold}
# --sybil_diversity 1   adaptive attack: each Sybil adds its own N(0, I) noise
```

`results/` holds per-round metrics, on-chain transaction logs and run metadata for every run. Model checkpoints (`*.pt`) are not published because they are trained on MIMIC-IV. Without them, `make_figures.py` regenerates every panel except the ROC and precision–recall curves (`clin_b_roc`, `clin_c_pr`), which are included in `figures/` as generated locally.

## Public testnet deployments

**v3.0.** `FLRegistryRound` was deployed on 30 November 2026; `testnet_bench_r1.py` checks every attack case against the revert message of the rule under test (logs in `results_r1/testnet_r1_*`).

| Network | Registry | Contract |
|---|---|---|
| Arbitrum Sepolia | `FLRegistryRound` | [`0x97a088FccebDbd190723b908Bbdb41496aeff891`](https://sepolia.arbiscan.io/address/0x97a088FccebDbd190723b908Bbdb41496aeff891) |
| Ethereum Sepolia | `FLRegistryRound` | [`0xB4f1377012d73e1316668263EFB42F3B5bBFd919`](https://sepolia.etherscan.io/address/0xB4f1377012d73e1316668263EFB42F3B5bBFd919) |

**v2.x.** The allowlist (`FLRegistry`) and signed-credential (`FLRegistryZK`) registries were deployed on two public test networks in October 2026. Every deployment, authorisation, admitted commitment, `ModelUpdated` event and revocation can be inspected on the block explorers. Rejected attack attempts revert during gas estimation and are never mined, so they appear only in `results/testnet_*.csv`.

| Network | Registry | Contract |
|---|---|---|
| Ethereum Sepolia | `FLRegistry` | [`0x54e698E73F26e18B17071BA471Cc6a11B6d5D57f`](https://sepolia.etherscan.io/address/0x54e698E73F26e18B17071BA471Cc6a11B6d5D57f) |
| Ethereum Sepolia | `FLRegistryZK` | [`0x2730b56bc97560D342a2032F6C4239c56eB5667F`](https://sepolia.etherscan.io/address/0x2730b56bc97560D342a2032F6C4239c56eB5667F) |
| Arbitrum Sepolia | `FLRegistry` | [`0xc4Ed367EEA1a699435F8351039b21e154b728476`](https://sepolia.arbiscan.io/address/0xc4Ed367EEA1a699435F8351039b21e154b728476) |
| Arbitrum Sepolia | `FLRegistryZK` | [`0x759F85E519Cb6ABcFCe14A4833ef8C071490857E`](https://sepolia.arbiscan.io/address/0x759F85E519Cb6ABcFCe14A4833ef8C071490857E) |

**Superseded deployments.** An earlier `FLRegistryZK` (Sepolia `0xCec575aF1b32b6311f36BF17dE60f87dEA843058`, Arbitrum Sepolia `0xC15a68e0605614Ff4a7C7EEb4f81274A170BBf11`) signed credentials over (subject, expiresAt) only, so anyone could re-relay a public credential after its revocation and re-authorise the revoked address. The current version signs an issuance time as well and accepts a credential only if it was issued after the last accepted credential and the last revocation of its subject; the benchmark now tests this case (`replayed_vc_after_revocation`). Do not use the superseded addresses.

To check that these contracts were created from the code in this repository, without relying on an explorer:

```bash
npx hardhat compile                      # reproduces the bytecode in experiments/*.json from contracts/
cd experiments && python verify_deployments.py
```

`verify_deployments.py` fetches each creation transaction from a public RPC endpoint and confirms that its data equal the released bytecode plus the constructor arguments, that it created the listed address and that it was sent by the issuer. To repeat the benchmark with your own funded key: `TBFL_TESTNET_KEY=... python testnet_bench.py --network sepolia` (or `arbsepolia`).

## Experimental setup (summary)

| | |
|---|---|
| Data | MIMIC-IV v3.1: all 546,028 adult admissions, in-hospital mortality 2.16% |
| Features | 7 raw variables → 32 inputs (one-hot) |
| Federation | 10 clients, label-Dirichlet partition (α = 0.5); v3.0: by patient, per-client 80/20 patient split with 10% of training patients for validation, FedAvg weights before resampling, 5 seeds |
| Imbalance | SMOTETomek on each client's **training** split only; test sets keep the real prevalence |
| Model | MLP 32-64-32-1, FedProx (μ = 0.01), SGD (lr 0.01, momentum 0.9), E = 3, B = 32 |
| Attack | From round 10, S ∈ {2, 5, 10, 15} Sybils send the same N(0, I) vector and claim the mean client size; adaptive variant adds per-Sybil noise (σ = 1) |
| Defences | FedAvg, coordinate-wise median, trimmed mean, Krum, FoolsGold, identity gate (TBFL) |
| Ledger | Hardhat 2.22 (EVM, automine), Solidity 0.8.24, web3.py |

## Known limitations

- **Simulated federation.** The 10 clients are a statistical partition of one hospital's records, not independent institutions.
- **Repeated patients.** Fixed in v3.0: every partition and split is made by patient. In v2.x the unit was the admission, so a patient could appear in both training and test data.
- **Discharge-time features.** `num_diagnoses` and `num_procedures` are only complete at discharge, so the task is retrospective risk stratification, not early warning.
- **Local chain for training.** Federated runs use a local node; public test networks were used for the admission benchmark only. Mainnet costs are extrapolated from measured gas.
- **Per-submission round counter (v2.x only).** In `FLRegistry`/`FLRegistryZK`, `currentTask.round` increments on every accepted submission; `FLRegistryRound` (v3.0) has explicit rounds opened by the coordinator.
- **Insider attacks.** The identity gate does not defend against credentialed insiders that poison their own updates.

## How to cite

If you use this work, please cite the paper:

> R. Tertulino, R. Almeida and L. Alencar. *Trustworthy Blockchain-based Federated Learning for Electronic Health Records: Identity-Gated Participation against Sybil Attacks.* arXiv:2602.02629, 2026. [https://arxiv.org/abs/2602.02629](https://arxiv.org/abs/2602.02629)

```bibtex
@misc{tertulino2026tbfl,
  author        = {Tertulino, Rodrigo and Almeida, Ricardo and Alencar, Laercio},
  title         = {Trustworthy Blockchain-based Federated Learning for Electronic Health Records: Identity-Gated Participation against Sybil Attacks},
  year          = {2026},
  eprint        = {2602.02629},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CR},
  doi           = {10.48550/arXiv.2602.02629},
  url           = {https://arxiv.org/abs/2602.02629}
}
```

To cite the code and run logs themselves, use the Zenodo archive:

- **v3.0 (version used in the revised manuscript, PPNA revision 1):** [10.5281/zenodo.24747226](https://doi.org/10.5281/zenodo.24747226)
- **v2.1 (first PPNA submission):** [10.5281/zenodo.23836753](https://doi.org/10.5281/zenodo.23836753)
- **All versions (concept DOI, resolves to the latest release):** [10.5281/zenodo.23835125](https://doi.org/10.5281/zenodo.23835125)

Citation metadata is in [`CITATION.cff`](CITATION.cff); GitHub's "Cite this repository" button reads it.

## License

MIT (see [LICENSE](LICENSE)), except for `contracts/MerkleMembershipVerifier.sol` (GPL-3.0, generated by snarkJS). MIMIC-IV is subject to the PhysioNet Credentialed Health Data Use Agreement.
