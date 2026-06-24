/**
 * Clinical alert thresholds.
 * Adjust based on patient population or clinical guidelines.
 */
const THRESHOLDS = {
  BPM_HIGH:   100,  // tachycardia
  BPM_LOW:     50,  // bradycardia
  TEMP_HIGH:   38.0, // fever (°C)
  TEMP_LOW:    36.0, // hypothermia (°C)
};

/**
 * Evaluate vital signs and return an alert descriptor.
 *
 * @param {number} temperature - body temperature in °C
 * @param {number} bpm         - beats per minute
 * @returns {{ isAlert: boolean, types: string[] }}
 */
function evaluateAlerts(temperature, bpm) {
  const types = [];

  if (bpm > THRESHOLDS.BPM_HIGH)            types.push('TACHYCARDIA');
  if (bpm > 0 && bpm < THRESHOLDS.BPM_LOW)  types.push('BRADYCARDIA');
  if (temperature > THRESHOLDS.TEMP_HIGH)    types.push('FEVER');
  if (temperature < THRESHOLDS.TEMP_LOW)     types.push('HYPOTHERMIA');

  return { isAlert: types.length > 0, types };
}

module.exports = { evaluateAlerts, THRESHOLDS };
