const Joi = require('joi');

const readingSchema = Joi.object({
  deviceId: Joi.string().max(64).default('UNKNOWN'),
  HR:       Joi.number().min(0).max(300).required()
                .messages({ 'any.required': 'HR (heart rate bpm) is required' }),
  Temp:     Joi.number().min(20).max(45).required()
                .messages({ 'any.required': 'Temp (°C) is required' }),
  SpO2:     Joi.number().min(0).max(100).required()
                .messages({ 'any.required': 'SpO2 (%) is required' }),
  RespRate: Joi.number().min(0).max(60).required()
                .messages({ 'any.required': 'RespRate (breaths/min) is required' }),
});

function validateReading(req, res, next) {
  const { error, value } = readingSchema.validate(req.body, { abortEarly: false });
  if (error) {
    return res.status(400).json({
      error:   'Validation failed',
      details: error.details.map(d => d.message),
      required: ['HR', 'Temp', 'SpO2', 'RespRate'],
    });
  }
  req.body = value;
  next();
}

module.exports = { validateReading };
