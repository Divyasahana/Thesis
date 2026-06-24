const { ethers } = require('ethers');
const crypto     = require('crypto');

const ABI = [
  // Device registry
  'function registerDevice(string calldata deviceId) external',
  'function isDeviceRegistered(string calldata deviceId) external view returns (bool)',
  'function getDevice(string calldata deviceId) external view returns (bool, address, uint256)',

  // Critical alerts
  'function raiseAlert(string calldata deviceId, bytes32 dataHash, string calldata label, uint256 hr, uint256 tempScaled, uint256 spo2, uint256 respRate, uint256 confidence) external returns (uint256)',
  'function acknowledgeAlert(uint256 alertId) external',
  'function escalateAlert(uint256 alertId) external',
  'function alertCount() external view returns (uint256)',
  'function getAlert(uint256 alertId) external view returns (tuple(uint256 id, string deviceId, bytes32 dataHash, string label, uint256 hrScaled, uint256 tempScaled, uint256 spo2, uint256 respRate, uint256 confidence, uint256 raisedAt, bool acknowledged, address acknowledgedBy, uint256 acknowledgedAt, bool escalated, uint256 escalatedAt))',
  'function getPendingAlerts() external view returns (tuple(uint256 id, string deviceId, bytes32 dataHash, string label, uint256 hrScaled, uint256 tempScaled, uint256 spo2, uint256 respRate, uint256 confidence, uint256 raisedAt, bool acknowledged, address acknowledgedBy, uint256 acknowledgedAt, bool escalated, uint256 escalatedAt)[])',

  // Batch hashing
  'function storeBatchHash(bytes32 dataHash, bool isAlert, string calldata alertType) external',
  'function batchCount() external view returns (uint256)',

  // Events
  'event CriticalAlertRaised(uint256 indexed alertId, string deviceId, string label, uint256 timestamp)',
  'event AlertAcknowledged(uint256 indexed alertId, address acknowledgedBy, uint256 acknowledgedAt, uint256 responseTimeSeconds)',
  'event AlertEscalated(uint256 indexed alertId, string deviceId, uint256 escalatedAt, uint256 overdueBySeconds)',
  'event DeviceRegistered(string deviceId, address registeredBy, uint256 timestamp)',
];

const ACK_WINDOW_SECONDS = 15 * 60; // must match contract constant

let provider = null;
let wallet   = null;
let contract = null;

async function init() {
  const { RPC_URL, PRIVATE_KEY, CONTRACT_ADDRESS } = process.env;
  if (!RPC_URL || !PRIVATE_KEY || !CONTRACT_ADDRESS) {
    console.warn('[Blockchain] Missing env vars — on-chain persistence DISABLED.');
    return;
  }
  try {
    provider = new ethers.JsonRpcProvider(RPC_URL);
    const key = PRIVATE_KEY.startsWith('0x') ? PRIVATE_KEY : '0x' + PRIVATE_KEY;
    wallet    = new ethers.Wallet(key, provider);
    contract  = new ethers.Contract(ethers.getAddress(CONTRACT_ADDRESS), ABI, wallet);

    const network = await provider.getNetwork();
    console.log('[Blockchain] Connected to chain', network.chainId.toString(), '| Wallet:', wallet.address);
  } catch (err) {
    console.error('[Blockchain] Init failed:', err.message);
    contract = null;
  }
}

// ── Device Registry ───────────────────────────────────────────────────────────

async function registerDevice(deviceId) {
  if (!contract) return null;
  try {
    const tx      = await contract.registerDevice(deviceId, { gasLimit: 150_000 });
    const receipt = await tx.wait(1);
    console.log('[Blockchain] Device registered:', deviceId, 'tx:', receipt.hash);
    return receipt.hash;
  } catch (err) {
    // "DeviceAlreadyRegistered" is not an error — it's fine
    if (err.message?.includes('DeviceAlreadyRegistered')) {
      console.log('[Blockchain] Device already registered:', deviceId);
      return 'already_registered';
    }
    console.error('[Blockchain] registerDevice failed:', err.shortMessage ?? err.message);
    return null;
  }
}

async function isDeviceRegistered(deviceId) {
  if (!contract) return true; // if blockchain disabled, don't block data
  try {
    return await contract.isDeviceRegistered(deviceId);
  } catch (err) {
    console.error('[Blockchain] isDeviceRegistered failed:', err.message);
    return true; // fail open — don't block data collection
  }
}

// ── Critical Alert ────────────────────────────────────────────────────────────

async function raiseAlert(reading, prediction) {
  if (!contract) return null;

  const canonical = JSON.stringify({
    HR: reading.HR, Temp: reading.Temp,
    SpO2: reading.SpO2, RespRate: reading.RespRate,
    label: prediction.label,
  });
  const hashHex   = '0x' + crypto.createHash('sha256').update(canonical).digest('hex');
  const dataHash  = ethers.zeroPadValue(ethers.getBytes(hashHex), 32);

  try {
    const tx = await contract.raiseAlert(
      reading.deviceId,
      dataHash,
      prediction.label,
      Math.round(reading.HR),
      Math.round(reading.Temp * 100),   // e.g. 38.65 → 3865
      Math.round(reading.SpO2),
      Math.round(reading.RespRate),
      Math.round((prediction.confidence ?? 0) * 10000), // e.g. 0.875 → 8750
      { gasLimit: 200_000 }
    );
    const receipt = await tx.wait(1);
    // Parse alertId from the CriticalAlertRaised event
    const event   = receipt.logs
      .map(log => { try { return contract.interface.parseLog(log); } catch { return null; } })
      .find(e => e?.name === 'CriticalAlertRaised');
    const alertId = event ? Number(event.args.alertId) : null;
    console.log('[Blockchain] Alert raised. id=' + alertId + ' label=' + prediction.label + ' tx=' + receipt.hash);
    return { txHash: receipt.hash, alertId };
  } catch (err) {
    console.error('[Blockchain] raiseAlert failed:', err.shortMessage ?? err.message);
    return null;
  }
}

async function getPendingAlerts() {
  if (!contract) return [];
  try {
    const raw = await contract.getPendingAlerts();
    const now = Math.floor(Date.now() / 1000);
    return raw.map(a => ({
      id:               Number(a.id),
      deviceId:         a.deviceId,
      label:            a.label,
      hr:               Number(a.hrScaled),
      temp:             Number(a.tempScaled) / 100,
      spo2:             Number(a.spo2),
      respRate:         Number(a.respRate),
      confidence:       Number(a.confidence) / 10000,
      raisedAt:         new Date(Number(a.raisedAt) * 1000).toISOString(),
      secondsRemaining: Math.max(0, ACK_WINDOW_SECONDS - (now - Number(a.raisedAt))),
      overdue:          now - Number(a.raisedAt) > ACK_WINDOW_SECONDS,
      acknowledged:     a.acknowledged,
      escalated:        a.escalated,
    }));
  } catch (err) {
    console.error('[Blockchain] getPendingAlerts failed:', err.message);
    return [];
  }
}

// ── Batch Hash (existing) ─────────────────────────────────────────────────────

function hashBatch(readings) {
  const canonical = JSON.stringify(readings.map(r => ({
    HR: r.HR, Temp: r.Temp, SpO2: r.SpO2, RespRate: r.RespRate,
    label: r.prediction?.label, createdAt: r.createdAt?.toISOString?.() ?? r.createdAt,
  })));
  return '0x' + crypto.createHash('sha256').update(canonical).digest('hex');
}

async function storeBatchHash(readings, isAlert, alertType = '') {
  if (!contract) return null;
  const hexHash     = hashBatch(readings);
  const hashBytes32 = ethers.zeroPadValue(ethers.getBytes(hexHash), 32);
  try {
    const tx      = await contract.storeBatchHash(hashBytes32, isAlert, alertType, { gasLimit: 120_000 });
    const receipt = await tx.wait(1);
    console.log('[Blockchain] Batch stored. tx=' + receipt.hash);
    return receipt.hash;
  } catch (err) {
    console.error('[Blockchain] storeBatchHash failed:', err.shortMessage ?? err.message);
    return null;
  }
}

module.exports = { init, registerDevice, isDeviceRegistered, raiseAlert, getPendingAlerts, hashBatch, storeBatchHash };
