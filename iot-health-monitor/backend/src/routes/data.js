/**
 * POST /api/data        — receive vitals from ESP32 / simulator
 * GET  /api/data        — paginated history
 * GET  /api/data/latest — most recent reading for a device
 */
const express  = require('express');
const crypto   = require('crypto');
const router   = express.Router();

const Reading             = require('../models/Reading');
const { validateReading } = require('../middleware/validate');
const mlService           = require('../services/mlService');
const blockchainService   = require('../services/blockchainService');

const BATCH_SIZE    = parseInt(process.env.BATCH_SIZE || '10', 10);
const HISTORY_LEN   = 11; // pass last 11 readings so LSTM gets full 12-step window

(async () => {
  await blockchainService.init();

  const health = await mlService.checkFlaskHealth();
  if (health.status === 'ok') {
    console.log('[ML] Flask ensemble ready. Models:', health.label_classes?.join(', '));
  } else {
    console.warn('[ML] Flask API not reachable:', health.status,
      '— run: python F:/resetDivya/FApp.py');
  }
})();

// ── POST /api/data ────────────────────────────────────────────────────────────
router.post('/data', validateReading, async (req, res) => {
  const { deviceId, HR, Temp, SpO2, RespRate } = req.body;

  try {
    // Fetch recent readings for this device to build the LSTM history window
    const recentReadings = await Reading.find({ deviceId })
      .sort({ createdAt: -1 })
      .limit(HISTORY_LEN)
      .lean();

    // Flask expects oldest-first and uses the same field names (HR, Temp, SpO2, RespRate)
    const history = recentReadings.reverse().map(r => ({
      HR:       r.HR,
      Temp:     r.Temp,
      SpO2:     r.SpO2,
      RespRate: r.RespRate,
    }));

    // Call your trained ensemble
    const prediction = await mlService.predict({ HR, Temp, SpO2, RespRate }, history);

    // Auto-register device on first seen reading (fire-and-forget)
    blockchainService.registerDevice(deviceId).catch(() => {});

    // Save to MongoDB
    const reading = await Reading.create({
      deviceId, HR, Temp, SpO2, RespRate, prediction,
    });

    // Raise on-chain alert IMMEDIATELY for critical/device_error — not batched
    if (prediction.alert) {
      blockchainService.raiseAlert(
        { deviceId, HR, Temp, SpO2, RespRate },
        prediction
      ).catch(err => console.error('[Alert]', err.message));
    }

    // Batch hash commit every BATCH_SIZE readings
    tryCommitBatch(deviceId).catch(err =>
      console.error('[BatchCommit]', err.message)
    );

    return res.status(201).json({
      id:         reading._id,
      prediction,
      timestamp:  reading.createdAt,
    });
  } catch (err) {
    console.error('[POST /data]', err.message);

    // If Flask is down, return a 503 so the simulator knows
    if (err.message.includes('unreachable') || err.message.includes('timed out')) {
      return res.status(503).json({
        error:  'ML service unavailable',
        detail: 'Make sure FApp.py is running: python F:/resetDivya/FApp.py',
      });
    }
    return res.status(500).json({ error: 'Failed to process reading' });
  }
});

// ── GET /api/data ─────────────────────────────────────────────────────────────
router.get('/data', async (req, res) => {
  const { deviceId, limit = 50, since } = req.query;
  const filter = {};
  if (deviceId) filter.deviceId  = deviceId;
  if (since)    filter.createdAt = { $gte: new Date(since) };

  try {
    const readings = await Reading.find(filter)
      .sort({ createdAt: -1 })
      .limit(Math.min(Number(limit), 500))
      .lean();
    return res.json({ count: readings.length, data: readings });
  } catch (err) {
    return res.status(500).json({ error: err.message });
  }
});

// ── GET /api/data/latest ──────────────────────────────────────────────────────
router.get('/data/latest', async (req, res) => {
  const { deviceId = 'ESP32-SIM-01' } = req.query;
  try {
    const reading = await Reading.findOne({ deviceId }).sort({ createdAt: -1 }).lean();
    if (!reading) return res.status(404).json({ error: 'No data available yet' });
    return res.json(reading);
  } catch (err) {
    return res.status(500).json({ error: err.message });
  }
});

// ── Batch blockchain commit ───────────────────────────────────────────────────
async function tryCommitBatch(deviceId) {
  const unbatched = await Reading.find({ deviceId, batchId: null })
    .sort({ createdAt: 1 })
    .limit(BATCH_SIZE);

  if (unbatched.length < BATCH_SIZE) return;

  const batchId  = crypto.randomUUID();
  const hasAlert = unbatched.some(r => r.prediction?.alert);
  const alertTypes = [...new Set(
    unbatched.filter(r => r.prediction?.alert)
             .map(r => r.prediction.label)
  )].join(',');

  const txHash = await blockchainService.storeBatchHash(unbatched, hasAlert, alertTypes);

  await Reading.updateMany(
    { _id: { $in: unbatched.map(r => r._id) } },
    { batchId, ...(txHash && { blockchainTxHash: txHash }) }
  );

  console.log(`[Batch] ${BATCH_SIZE} readings committed. batchId=${batchId} tx=${txHash ?? 'disabled'}`);
}

module.exports = router;
