require('@nomicfoundation/hardhat-toolbox');
require('dotenv').config();

/** @type {import('hardhat/config').HardhatUserConfig} */
module.exports = {
  solidity: {
    version: '0.8.19',
    settings: {
      optimizer: { enabled: true, runs: 200 },
    },
  },
  networks: {
    // Polygon Amoy testnet (replaces Mumbai)
    amoy: {
      url:      process.env.RPC_URL || '',
      accounts: process.env.PRIVATE_KEY ? [`0x${process.env.PRIVATE_KEY.replace(/^0x/, '')}`] : [],
      chainId:  80002,
    },
    // Local Hardhat node: npx hardhat node
    localhost: {
      url:     'http://127.0.0.1:8545',
      chainId: 31337,
    },
  },
};
