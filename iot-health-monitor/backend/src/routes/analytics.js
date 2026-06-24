const express = require('express');
const router  = express.Router();
const Reading = require('../models/Reading');

// ── GET /api/analytics/stats ──────────────────────────────────────────────────
router.get('/analytics/stats', async (req, res) => {
  const { deviceId } = req.query;
  const match = deviceId ? { deviceId } : {};

  try {
    const [total, critical, deviceError, last24h, labelCounts] = await Promise.all([
      Reading.countDocuments(match),
      Reading.countDocuments({ ...match, 'prediction.label': 'critical' }),
      Reading.countDocuments({ ...match, 'prediction.label': 'device_error' }),
      Reading.countDocuments({
        ...match,
        createdAt: { $gte: new Date(Date.now() - 24 * 60 * 60 * 1000) },
      }),
      Reading.aggregate([
        { $match: match },
        { $group: { _id: '$prediction.label', count: { $sum: 1 } } },
        { $sort: { count: -1 } },
      ]),
    ]);

    res.json({
      total,
      normal:       total - critical - deviceError,
      critical,
      device_error: deviceError,
      last24h,
      labelBreakdown: labelCounts.map(l => ({ label: l._id, count: l.count })),
    });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

// ── GET /api/analytics/anomalies ──────────────────────────────────────────────
// Returns critical + device_error readings (both are alert states)
router.get('/analytics/anomalies', async (req, res) => {
  const { deviceId, limit = 100 } = req.query;
  const match = {
    ...(deviceId && { deviceId }),
    'prediction.alert': true,
  };

  try {
    const anomalies = await Reading.find(match)
      .sort({ createdAt: -1 })
      .limit(Math.min(Number(limit), 200))
      .lean();
    res.json({ count: anomalies.length, data: anomalies });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

// ── GET /api/blockchain/records ───────────────────────────────────────────────
router.get('/blockchain/records', async (req, res) => {
  try {
    const batches = await Reading.aggregate([
      { $match: { batchId: { $ne: null } } },
      {
        $group: {
          _id:          '$batchId',
          txHash:       { $first: '$blockchainTxHash' },
          readingCount: { $sum: 1 },
          hasAlert:     { $max: '$prediction.alert' },
          labels:       { $push: '$prediction.label' },
          firstReading: { $min: '$createdAt' },
          lastReading:  { $max: '$createdAt' },
          avgTemp:      { $avg: '$Temp' },   // correct field name
          avgHR:        { $avg: '$HR' },     // correct field name
        },
      },
      { $sort: { lastReading: -1 } },
      { $limit: 50 },
    ]);

    const records = batches.map(b => ({
      batchId:      b._id,
      txHash:       b.txHash,
      readingCount: b.readingCount,
      hasAlert:     b.hasAlert ?? false,
      labels:       [...new Set(b.labels)],
      firstReading: b.firstReading,
      lastReading:  b.lastReading,
      avgTemp:      b.avgTemp != null ? parseFloat(b.avgTemp.toFixed(2)) : null,
      avgHR:        b.avgHR   != null ? Math.round(b.avgHR)              : null,
      polygonscan:  b.txHash
        ? 'https://amoy.polygonscan.com/tx/' + b.txHash
        : null,
    }));

    res.json({ count: records.length, data: records });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

// ── GET /api/blockchain/alerts/pending ────────────────────────────────────────
router.get('/blockchain/alerts/pending', async (req, res) => {
  const blockchainService = require('../services/blockchainService');
  try {
    const alerts = await blockchainService.getPendingAlerts();
    res.json({ count: alerts.length, data: alerts });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

module.exports = router;
