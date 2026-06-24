export default function AlertBanner({ prediction }) {
  if (!prediction?.alert || !prediction?.alert_message) return null;

  const isCritical    = prediction.label === 'critical';
  const isDeviceError = prediction.label === 'device_error';

  const bg     = isCritical ? '#450a0a' : '#431407';
  const border = isCritical ? '#dc2626' : '#f59e0b';
  const color  = isCritical ? '#fca5a5' : '#fde68a';

  return (
    <div role="alert" style={{ background: bg, border: `1px solid ${border}`, borderRadius: 8, padding: '0.875rem 1.25rem', marginBottom: '1rem', display: 'flex', gap: '0.75rem', alignItems: 'flex-start' }}>
      <span style={{ fontSize: 20, flexShrink: 0 }}>{isCritical ? '⚠' : '🔧'}</span>
      <p style={{ color, fontSize: 13, margin: 0 }}>{prediction.alert_message}</p>
    </div>
  );
}
