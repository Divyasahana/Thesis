/**
 * ML Inference module
 *
 * Loads a TensorFlow.js model from ./model/model.json
 * If the model file is absent, falls back to a clinically-grounded
 * rule-based classifier (same labels the training script produces).
 *
 * Input features: [temperature_normalised, bpm_normalised]
 * Output: probability of "abnormal" (sigmoid, 0-1)
 */
const tf   = require('@tensorflow/tfjs');
const fs   = require('fs');
const path = require('path');

let model = null;

// Normalisation bounds — must match the training script exactly
const NORM = {
  temperature: { min: 35.0, max: 42.0 },
  bpm:         { min: 40.0, max: 160.0 },
};

function normalise(value, { min, max }) {
  return Math.min(1, Math.max(0, (value - min) / (max - min)));
}

/**
 * Attempt to load the saved Keras/TF.js model.
 * Called once at server startup.
 */
async function loadModel() {
  const modelDir  = path.join(__dirname, 'model');
  const modelJson = path.join(modelDir, 'model.json');
  try {
    if (!fs.existsSync(modelJson)) throw new Error('model.json not found');
    const modelArtifacts = JSON.parse(fs.readFileSync(modelJson, 'utf8'));
    const weightPaths    = modelArtifacts.weightsManifest?.[0]?.paths ?? [];
    const weightBuffers  = weightPaths.map(p => fs.readFileSync(path.join(modelDir, p)));
    model = await tf.loadLayersModel(tf.io.fromMemory(modelArtifacts, weightBuffers));
    const dummy = tf.zeros([1, 2]);
    model.predict(dummy).dispose();
    dummy.dispose();
    console.log('[ML] Model loaded from', modelDir);
  } catch (err) {
    console.warn('[ML] Saved model not found — using rule-based fallback.', err.message);
    model = null;
  }
}

/**
 * Predict health status from a single vital-sign reading.
 *
 * @param {number} temperature - °C
 * @param {number} bpm
 * @returns {Promise<{ label: 'normal'|'abnormal', confidence: number }>}
 */
async function predict(temperature, bpm) {
  if (model) {
    const input  = tf.tensor2d([[
      normalise(temperature, NORM.temperature),
      normalise(bpm,         NORM.bpm),
    ]]);

    const output  = model.predict(input);
    const [score] = await output.data(); // P(abnormal)

    input.dispose();
    output.dispose();

    return {
      label:      score >= 0.5 ? 'abnormal' : 'normal',
      confidence: parseFloat((score >= 0.5 ? score : 1 - score).toFixed(4)),
    };
  }

  // Rule-based fallback mirrors training data labelling logic
  const abnormal =
    bpm > 100 || (bpm > 0 && bpm < 50) ||
    temperature > 38.0 || temperature < 36.0;

  return {
    label:      abnormal ? 'abnormal' : 'normal',
    confidence: 0.90,
  };
}

module.exports = { loadModel, predict };
