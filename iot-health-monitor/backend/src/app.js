/**
 * Health Monitor Backend — Express entry point
 */
require('dotenv').config({ path: require('path').resolve(__dirname, '../.env') });
const express  = require('express');
const helmet   = require('helmet');
const cors     = require('cors');
const mongoose = require('mongoose');

const dataRoutes      = require('./routes/data');
const analyticsRoutes = require('./routes/analytics');

const app  = express();
const PORT = process.env.PORT || 3000;

// ── Security & parsing middleware ─────────────────────────────────────────────
app.use(helmet());
app.use(cors({ origin: process.env.CORS_ORIGIN || '*' }));
app.use(express.json({ limit: '10kb' }));

// ── Routes ────────────────────────────────────────────────────────────────────
app.use('/api', dataRoutes);
app.use('/api', analyticsRoutes);

app.get('/health', (_req, res) =>
  res.json({ status: 'ok', ts: new Date().toISOString() })
);

// ── 404 ───────────────────────────────────────────────────────────────────────
app.use((_req, res) => res.status(404).json({ error: 'Not found' }));

// ── Global error handler ──────────────────────────────────────────────────────
app.use((err, _req, res, _next) => {
  console.error('[ERROR]', err);
  res.status(err.status || 500).json({ error: err.message || 'Internal server error' });
});

// ── Bootstrap ─────────────────────────────────────────────────────────────────
async function start() {
  try {
    await mongoose.connect(process.env.MONGODB_URI);
    console.log('[DB] MongoDB connected →', process.env.MONGODB_URI);

    app.listen(PORT, () => {
      console.log(`[API] Listening on port ${PORT} (${process.env.NODE_ENV})`);
    });
  } catch (err) {
    console.error('[FATAL] Startup failed:', err.message);
    process.exit(1);
  }
}

// Prevent unhandled promise rejections (e.g. blockchain timeouts) from
// crashing the process — log them instead
process.on('unhandledRejection', (reason) => {
  console.error('[UnhandledRejection]', reason?.message ?? reason);
});

start();
