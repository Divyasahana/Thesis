/**
 * ML Service — calls your Flask inference API (FApp.py) at port 5000.
 *
 * Your ensemble: Isolation Forest → XGBoost + LSTM → Soft Vote
 * Labels       : normal | critical | device_error
 * Inputs       : HR, Temp, SpO2, RespRate  (+  history for LSTM)
 */
const http = require('http');

const FLASK_URL = process.env.FLASK_ML_URL || 'http://127.0.0.1:5000';

/**
 * POST to your Flask /predict endpoint.
 *
 * @param {{ HR, Temp, SpO2, RespRate }} reading  - current vitals
 * @param {Array}                        history   - last N readings (same keys)
 * @returns {Promise<object>} full prediction response from Flask
 */
async function predict(reading, history = []) {
  const body = JSON.stringify({
    HR:       reading.HR,
    Temp:     reading.Temp,
    SpO2:     reading.SpO2,
    RespRate: reading.RespRate,
    history,
  });

  return new Promise((resolve, reject) => {
    const url    = new URL('/predict', FLASK_URL);
    const options = {
      hostname: url.hostname,
      port:     url.port || 5000,
      path:     url.pathname,
      method:   'POST',
      headers:  {
        'Content-Type':   'application/json',
        'Content-Length': Buffer.byteLength(body),
      },
    };

    const req = http.request(options, res => {
      let data = '';
      res.on('data', chunk => { data += chunk; });
      res.on('end', () => {
        try {
          const json = JSON.parse(data);
          if (res.statusCode !== 200) {
            return reject(new Error(`Flask API error ${res.statusCode}: ${json.error ?? data}`));
          }
          resolve(json.prediction); // return only the prediction block
        } catch (e) {
          reject(new Error('Flask returned non-JSON: ' + data.slice(0, 100)));
        }
      });
    });

    req.on('error', err =>
      reject(new Error(`Flask unreachable at ${FLASK_URL}: ${err.message}`))
    );
    req.setTimeout(8000, () => {
      req.destroy();
      reject(new Error('Flask request timed out'));
    });

    req.write(body);
    req.end();
  });
}

/**
 * Quick health check — call before startup to verify Flask is running.
 */
async function checkFlaskHealth() {
  return new Promise(resolve => {
    const url     = new URL('/health', FLASK_URL);
    const req     = http.get(`${FLASK_URL}/health`, res => {
      let data = '';
      res.on('data', c => { data += c; });
      res.on('end', () => {
        try {
          const json = JSON.parse(data);
          resolve(json);
        } catch {
          resolve({ status: 'unknown' });
        }
      });
    });
    req.on('error', () => resolve({ status: 'unreachable' }));
    req.setTimeout(3000, () => { req.destroy(); resolve({ status: 'timeout' }); });
  });
}

module.exports = { predict, checkFlaskHealth };
