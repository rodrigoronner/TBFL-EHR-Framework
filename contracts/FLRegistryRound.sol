// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/**
 * @title FLRegistryRound
 * @dev Round-bound admission registry for identity-gated federated learning (TBFL, revision R1).
 *
 * Compared with FLRegistryZK (named path), this contract adds:
 *
 *  1. Institution-keyed credentials. A Verifiable Credential binds an institution identifier
 *     (bytes32, e.g. keccak256 of the hospital's DID or licence number) to ONE active subject
 *     address. Issuing a credential to a new address for the same institution (key rotation)
 *     atomically deauthorizes the previous address, and an address can never hold credentials
 *     of two institutions. Hence at most one authorized address per institution at any time.
 *
 *  2. Per-institution credential nonces instead of issuance timestamps. A credential is
 *     accepted only if its nonce equals the institution's last nonce + 1. Revocation consumes
 *     a nonce, so any credential signed before the revocation (and not yet relayed) is void.
 *     No assumption about the issuer's clock is needed.
 *
 *  3. Rounds. The coordinator opens round r with a block deadline. submitUpdate(r, h) is
 *     admitted only if r is the open round, the deadline has not passed, the sender holds a
 *     valid credential, and its institution has not yet committed in round r. Duplicate
 *     submissions, cross-round replay and late commitments therefore revert, and the admitted
 *     set of round r is exactly {commitments[r][i] != 0}, fixed by ledger ordering.
 *
 * The commitment h is computed off-chain as SHA-256(round || sender || n_k || w_k), so the
 * declared sample size n_k used for weighting is also bound to the admitted record.
 */
contract FLRegistryRound {
    address public immutable trustedIssuer;
    address public immutable coordinator;

    struct Credential {
        address holder;     // active subject address (0 if none)
        uint64 expiresAt;   // unix time
        uint64 nonce;       // last consumed nonce (issuance or revocation)
        bool revoked;
    }

    mapping(bytes32 => Credential) public credentials;      // institutionId => credential
    mapping(address => bytes32) public institutionOf;       // subject address => institutionId

    uint256 public currentRound;                            // 0 = no round opened yet
    uint256 public roundDeadline;                           // last block accepting commitments
    mapping(uint256 => mapping(bytes32 => bytes32)) public commitments; // round => inst => h
    mapping(uint256 => uint256) public admittedCount;       // round => #commitments

    event CredentialIssued(bytes32 indexed institution, address indexed subject,
                           uint64 expiresAt, uint64 nonce, address previousHolder);
    event CredentialRevoked(bytes32 indexed institution, address indexed subject, uint64 nonce);
    event RoundOpened(uint256 indexed round, uint256 deadlineBlock);
    event UpdateCommitted(uint256 indexed round, bytes32 indexed institution,
                          address indexed sender, bytes32 commitment);

    bytes32 private constant CREDENTIAL_TYPEHASH = keccak256(
        "HospitalCredential(bytes32 institution,address subject,uint64 expiresAt,uint64 nonce)");
    bytes32 private immutable DOMAIN_SEPARATOR;

    constructor(address coordinator_) {
        trustedIssuer = msg.sender;
        coordinator = coordinator_;
        DOMAIN_SEPARATOR = keccak256(abi.encode(
            keccak256("EIP712Domain(string name,string version,uint256 chainId,address verifyingContract)"),
            keccak256("TBFL-FLRegistryRound"), keccak256("1"), block.chainid, address(this)));
    }

    // ------------------------------------------------------------------ credentials

    /// @dev Anyone may relay a credential; validity rests on the issuer's EIP-712 signature.
    function authorize(bytes32 institution, address subject, uint64 expiresAt, uint64 nonce,
                       bytes calldata signature) external {
        bytes32 digest = keccak256(abi.encodePacked("\x19\x01", DOMAIN_SEPARATOR,
            keccak256(abi.encode(CREDENTIAL_TYPEHASH, institution, subject, expiresAt, nonce))));
        require(_recover(digest, signature) == trustedIssuer, "VC: bad issuer signature");
        require(institution != bytes32(0) && subject != address(0), "VC: empty field");
        require(expiresAt > block.timestamp, "VC: expired");
        Credential storage c = credentials[institution];
        require(nonce == c.nonce + 1, "VC: stale or out-of-order nonce");
        bytes32 owned = institutionOf[subject];
        require(owned == bytes32(0) || owned == institution, "VC: subject bound to another institution");

        address previous = c.holder;
        if (previous != address(0) && previous != subject) {
            delete institutionOf[previous];                  // key rotation: old address loses access
        }
        c.holder = subject;
        c.expiresAt = expiresAt;
        c.nonce = nonce;
        c.revoked = false;
        institutionOf[subject] = institution;
        emit CredentialIssued(institution, subject, expiresAt, nonce, previous);
    }

    /// @dev Revocation consumes a nonce, voiding any credential signed but not yet relayed.
    function revoke(bytes32 institution) external {
        require(msg.sender == trustedIssuer, "only issuer");
        Credential storage c = credentials[institution];
        c.revoked = true;
        c.nonce += 1;
        emit CredentialRevoked(institution, c.holder, c.nonce);
    }

    function isAuthorized(address subject) public view returns (bool) {
        bytes32 inst = institutionOf[subject];
        if (inst == bytes32(0)) return false;
        Credential storage c = credentials[inst];
        return c.holder == subject && !c.revoked && c.expiresAt > block.timestamp;
    }

    // ------------------------------------------------------------------ rounds

    function openRound(uint256 round, uint256 deadlineBlock) external {
        require(msg.sender == coordinator, "only coordinator");
        require(round == currentRound + 1, "round: not sequential");
        require(deadlineBlock >= block.number, "round: deadline in the past");
        currentRound = round;
        roundDeadline = deadlineBlock;
        emit RoundOpened(round, deadlineBlock);
    }

    function submitUpdate(uint256 round, bytes32 commitment) external {
        require(round == currentRound && round != 0, "round: not the open round");
        require(block.number <= roundDeadline, "round: deadline passed");
        require(isAuthorized(msg.sender), "access denied: no valid credential");
        require(commitment != bytes32(0), "empty commitment");
        bytes32 inst = institutionOf[msg.sender];
        require(commitments[round][inst] == bytes32(0), "round: institution already committed");
        commitments[round][inst] = commitment;
        admittedCount[round] += 1;
        emit UpdateCommitted(round, inst, msg.sender, commitment);
    }

    // ------------------------------------------------------------------ internal

    function _recover(bytes32 digest, bytes calldata sig) private pure returns (address) {
        require(sig.length == 65, "bad signature length");
        bytes32 r; bytes32 s; uint8 v;
        assembly {
            r := calldataload(sig.offset)
            s := calldataload(add(sig.offset, 32))
            v := byte(0, calldataload(add(sig.offset, 64)))
        }
        // reject malleable (high-s) signatures
        require(uint256(s) <= 0x7FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF5D576E7357A4501DDFE92F46681B20A0, "bad s");
        address a = ecrecover(digest, v, r, s);
        require(a != address(0), "bad signature");
        return a;
    }
}
