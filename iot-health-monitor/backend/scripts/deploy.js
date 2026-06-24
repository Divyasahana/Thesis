const { ethers } = require('hardhat');

async function main() {
  const [deployer] = await ethers.getSigners();
  const balance    = await ethers.provider.getBalance(deployer.address);
  console.log('Deployer:', deployer.address);
  console.log('Balance: ', ethers.formatEther(balance), 'ETH/MATIC');

  console.log('\nDeploying HealthMonitorV2…');
  const Factory = await ethers.getContractFactory('HealthMonitorV2');
  const contract = await Factory.deploy();
  await contract.waitForDeployment();

  const address = await contract.getAddress();
  console.log('Contract deployed at:', address);
  console.log('\n→ Add to your .env file:');
  console.log('  CONTRACT_ADDRESS=' + address);
}

main().catch(err => { console.error(err); process.exit(1); });
