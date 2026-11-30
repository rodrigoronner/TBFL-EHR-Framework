// Unit and randomized invariant tests for FLRegistryRound (revision R1).
// Run: npx hardhat test test/FLRegistryRound.test.js
const { expect } = require("chai");
const { ethers } = require("hardhat");
const { mine, time } = require("@nomicfoundation/hardhat-network-helpers");

const YEAR = 365 * 24 * 3600;
const inst = (name) => ethers.id(`did:web:${name}`);
const h = (s) => ethers.id(s);

async function sign(reg, signer, institution, subject, expiresAt, nonce) {
  const domain = { name: "TBFL-FLRegistryRound", version: "1",
    chainId: (await ethers.provider.getNetwork()).chainId, verifyingContract: await reg.getAddress() };
  const types = { HospitalCredential: [
    { name: "institution", type: "bytes32" }, { name: "subject", type: "address" },
    { name: "expiresAt", type: "uint64" }, { name: "nonce", type: "uint64" }] };
  return signer.signTypedData(domain, types, { institution, subject, expiresAt, nonce });
}

describe("FLRegistryRound", function () {
  let reg, issuer, coord, A, A2, B, X, exp;

  beforeEach(async () => {
    [issuer, coord, A, A2, B, X] = await ethers.getSigners();
    reg = await (await ethers.getContractFactory("FLRegistryRound")).connect(issuer).deploy(coord.address);
    exp = (await time.latest()) + YEAR;
  });

  const issue = async (name, subj, nonce, relayer = subj) =>
    reg.connect(relayer).authorize(inst(name), subj.address, exp, nonce,
      await sign(reg, issuer, inst(name), subj.address, exp, nonce));

  const open = async (r, blocks = 10) =>
    reg.connect(coord).openRound(r, (await ethers.provider.getBlockNumber()) + blocks);

  describe("credentials", () => {
    it("accepts an issuer-signed credential relayed by anyone", async () => {
      await issue("hA", A, 1, X);
      expect(await reg.isAuthorized(A.address)).to.equal(true);
    });
    it("rejects a forged credential", async () => {
      const sig = await sign(reg, X, inst("hX"), X.address, exp, 1);
      await expect(reg.connect(X).authorize(inst("hX"), X.address, exp, 1, sig))
        .to.be.revertedWith("VC: bad issuer signature");
    });
    it("rejects a credential replayed for another subject", async () => {
      const sig = await sign(reg, issuer, inst("hA"), A.address, exp, 1);
      await expect(reg.connect(X).authorize(inst("hA"), X.address, exp, 1, sig))
        .to.be.revertedWith("VC: bad issuer signature");
    });
    it("rejects replay of an already used credential (same nonce)", async () => {
      const sig = await sign(reg, issuer, inst("hA"), A.address, exp, 1);
      await reg.authorize(inst("hA"), A.address, exp, 1, sig);
      await expect(reg.authorize(inst("hA"), A.address, exp, 1, sig))
        .to.be.revertedWith("VC: stale or out-of-order nonce");
    });
    it("accepts two credentials issued in the same second (nonce, not timestamp)", async () => {
      await issue("hA", A, 1);
      await issue("hA", A, 2);
      expect((await reg.credentials(inst("hA"))).nonce).to.equal(2n);
    });
    it("rejects an expired credential", async () => {
      const past = (await time.latest()) - 1;
      const sig = await sign(reg, issuer, inst("hA"), A.address, past, 1);
      await expect(reg.authorize(inst("hA"), A.address, past, 1, sig)).to.be.revertedWith("VC: expired");
    });
    it("key rotation deauthorizes the previous address atomically", async () => {
      await issue("hA", A, 1);
      await issue("hA", A2, 2);
      expect(await reg.isAuthorized(A.address)).to.equal(false);
      expect(await reg.isAuthorized(A2.address)).to.equal(true);
      expect(await reg.institutionOf(A.address)).to.equal(ethers.ZeroHash);
    });
    it("an address cannot hold credentials of two institutions", async () => {
      await issue("hA", A, 1);
      await expect(issue("hB", A, 1)).to.be.revertedWith("VC: subject bound to another institution");
    });
    it("revocation voids the holder and any credential signed before it", async () => {
      await issue("hA", A, 1);
      const pending = await sign(reg, issuer, inst("hA"), A.address, exp, 2); // signed, not relayed
      await reg.connect(issuer).revoke(inst("hA"));
      expect(await reg.isAuthorized(A.address)).to.equal(false);
      await expect(reg.authorize(inst("hA"), A.address, exp, 2, pending))
        .to.be.revertedWith("VC: stale or out-of-order nonce");
      await issue("hA", A, 3);                                   // fresh credential re-enables
      expect(await reg.isAuthorized(A.address)).to.equal(true);
    });
    it("only the issuer can revoke", async () => {
      await expect(reg.connect(X).revoke(inst("hA"))).to.be.revertedWith("only issuer");
    });
    it("credential expiry removes access", async () => {
      await issue("hA", A, 1);
      await time.increaseTo(exp + 1);
      expect(await reg.isAuthorized(A.address)).to.equal(false);
    });
  });

  describe("rounds", () => {
    beforeEach(async () => { await issue("hA", A, 1); await issue("hB", B, 1); });

    it("only the coordinator opens rounds, sequentially", async () => {
      await expect(reg.connect(A).openRound(1, 999)).to.be.revertedWith("only coordinator");
      await expect(reg.connect(coord).openRound(2, 999)).to.be.revertedWith("round: not sequential");
      await open(1);
      expect(await reg.currentRound()).to.equal(1n);
    });
    it("admits one commitment per institution and round", async () => {
      await open(1);
      await expect(reg.connect(A).submitUpdate(1, h("a1")))
        .to.emit(reg, "UpdateCommitted").withArgs(1, inst("hA"), A.address, h("a1"));
      await expect(reg.connect(A).submitUpdate(1, h("a1'")))
        .to.be.revertedWith("round: institution already committed");
      await reg.connect(B).submitUpdate(1, h("b1"));
      expect(await reg.admittedCount(1)).to.equal(2n);
    });
    it("a rotated key cannot commit twice for the same institution in a round", async () => {
      await open(1);
      await reg.connect(A).submitUpdate(1, h("a1"));
      await issue("hA", A2, 2);
      await expect(reg.connect(A2).submitUpdate(1, h("a1-rot")))
        .to.be.revertedWith("round: institution already committed");
    });
    it("rejects submissions for past or future rounds (cross-round replay)", async () => {
      await open(1);
      await reg.connect(A).submitUpdate(1, h("a1"));
      await open(2);
      await expect(reg.connect(A).submitUpdate(1, h("a1"))).to.be.revertedWith("round: not the open round");
      await expect(reg.connect(A).submitUpdate(3, h("a3"))).to.be.revertedWith("round: not the open round");
      await reg.connect(A).submitUpdate(2, h("a1"));  // same h allowed in a new round; off-chain h binds t
    });
    it("rejects late commitments after the deadline block", async () => {
      await open(1, 2);
      await mine(3);
      await expect(reg.connect(A).submitUpdate(1, h("late"))).to.be.revertedWith("round: deadline passed");
    });
    it("rejects unauthorized senders and revoked holders", async () => {
      await open(1);
      await expect(reg.connect(X).submitUpdate(1, h("x"))).to.be.revertedWith("access denied: no valid credential");
      await reg.connect(issuer).revoke(inst("hB"));
      await expect(reg.connect(B).submitUpdate(1, h("b"))).to.be.revertedWith("access denied: no valid credential");
    });
    it("rejects submissions before any round is opened and empty commitments", async () => {
      await expect(reg.connect(A).submitUpdate(0, h("a"))).to.be.revertedWith("round: not the open round");
      await open(1);
      await expect(reg.connect(A).submitUpdate(1, ethers.ZeroHash)).to.be.revertedWith("empty commitment");
    });
  });

  describe("randomized invariants", () => {
    it("at most one authorized address per institution, at most one commitment per (round, institution), only credentialed senders admitted", async function () {
      this.timeout(120000);
      const signers = (await ethers.getSigners()).slice(2, 14);          // 12 candidate addresses
      const names = ["h0", "h1", "h2", "h3"];
      const nonce = Object.fromEntries(names.map((n) => [n, 0]));
      let seed = 12345;                                  // mulberry32: uniform in all bits
      const rand = (k) => {
        seed = (seed + 0x6D2B79F5) | 0;
        let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return (((t ^ (t >>> 14)) >>> 0) % k);
      };
      let round = 0;
      const committed = new Set();
      for (let step = 0; step < 400; step++) {
        const op = rand(10);
        const n = names[rand(names.length)];
        let s = signers[rand(signers.length)];
        try {
          if (op < 3) {                                   // issue / rotate (sometimes stale nonce)
            const nn = rand(5) === 0 ? nonce[n] : nonce[n] + 1;
            await issue(n, s, nn, s);
            nonce[n] = nn;
          } else if (op === 3) {
            await reg.connect(issuer).revoke(inst(n)); nonce[n] += 1;
          } else if (op === 4) {
            round += 1; await open(round, 5 + rand(10));
          } else {
            const r = rand(4) === 0 ? round + rand(3) - 1 : round;
            if (rand(4) !== 0) {                         // mostly current holders, sometimes anyone
              const holder = (await reg.credentials(inst(n))).holder;
              const sg = signers.find((x) => x.address === holder);
              if (sg) s = sg;
            }
            const wasAuth = await reg.isAuthorized(s.address);
            const tx = await reg.connect(s).submitUpdate(r, h(`u${step}`));
            const rc = await tx.wait();
            const ev = rc.logs.map((l) => reg.interface.parseLog(l)).find((e) => e && e.name === "UpdateCommitted");
            const key = `${ev.args.round}-${ev.args.institution}`;
            expect(wasAuth).to.equal(true);
            expect(committed.has(key)).to.equal(false);   // never two commitments for (round, inst)
            committed.add(key);
          }
        } catch (e) {
          if (e.name === "AssertionError") throw e;          // reverts are expected; assertion failures are not
        }
        // invariant: each institution has at most one address that isAuthorized
        const auth = {};
        for (const sg of signers) {
          if (await reg.isAuthorized(sg.address)) {
            const i = await reg.institutionOf(sg.address);
            expect(auth[i]).to.equal(undefined);
            auth[i] = sg.address;
          }
        }
      }
      // the run must exercise the admission path, not only reverts
      expect(round).to.be.greaterThan(5);
      expect(committed.size).to.be.greaterThan(20);
      // on-chain counts agree with the observed admitted set
      for (let r = 1; r <= round; r++) {
        const seen = [...committed].filter((k) => k.startsWith(`${r}-`)).length;
        expect(await reg.admittedCount(r)).to.equal(BigInt(seen));
      }
    });
  });
});
