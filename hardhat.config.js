require("@nomicfoundation/hardhat-toolbox");

/** @type import('hardhat/config').HardhatUserConfig */
module.exports = {
  solidity: "0.8.24",
  networks: {
    // 400 contas: cada execução paralela usa um bloco próprio de 30 (--account_offset; run_r1.py)
    hardhat: {
      chainId: 31337,
      accounts: { count: 400, accountsBalance: "1000000000000000000000000" },
    },
  },
};
