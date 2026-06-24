import VitalCard   from './VitalCard.jsx';
import VitalChart  from './VitalChart.jsx';
import AlertBanner from './AlertBanner.jsx';
import { useVitals } from '../hooks/useVitals.js';

const DEVICE_ID = 'ESP32-SIM-01';

const LABEL_COLOR = {
  normal:       '#22c55e',
  critical:     '#ef4444',
  device_error: '#f59e0b',
  unknown:      '#94a3b8',
};

export default function Dashboard() {
  const { latest, history, error, loading } = useVitals(DEVICE_ID);

  if (loading) return <Centered>Connecting to device…</Centered>;
  if (error)   return <Centered style={{ color: '#ef4444' }}>Error: {error}</Centered>;

  const pred        = latest?.prediction ?? {};
  const label       = pred.label    ?? 'unknown';
  const color       = LABEL_COLOR[label];
  const confidence  = pred.confidence ? `${(pred.confidence * 100).toFixed(0)}%` : '';
  const lastUpdate  = latest?.createdAt ? new Date(latest.createdAt).toLocaleTimeString() : '—';

  return (
    <div style={{ maxWidth: 960, margin: '0 auto', padding: '2rem 1rem' }}>

      {/* Header */}
      <header style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', flexWrap: 'wrap', gap: 8, marginBottom: '1.5rem' }}>
        <div>
          <h1 style={{ fontSize: 22, fontWeight: 700, color: '#f1f5f9' }}>Health Monitor</h1>
          <p style={{ fontSize: 12, color: '#475569', marginTop: 2 }}>
            Device: {DEVICE_ID} · Updated: {lastUpdate}
          </p>
        </div>
        <span style={{ fontSize: 12, padding: '4px 12px', borderRadius: 99, background: `${color}22`, color, fontWeight: 700, border: `1px solid ${color}` }}>
          {label.replace('_', ' ').toUpperCase()}
        </span>
      </header>

      {/* Alert banner */}
      <AlertBanner prediction={pred} />

      {/* Vital cards — 4 vitals */}
      <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap', marginBottom: '1rem' }}>
        <VitalCard label="Heart Rate"  value={latest?.HR    ?? null} unit="BPM"          status={label} />
        <VitalCard label="Temperature" value={latest?.Temp  != null ? latest.Temp.toFixed(1)  : null} unit="°C" status={label} />
        <VitalCard label="SpO2"        value={latest?.SpO2  ?? null} unit="%"             status={label} />
        <VitalCard label="Resp Rate"   value={latest?.RespRate ?? null} unit="br/min"    status={label} />
      </div>

      {/* Prediction probability breakdown */}
      {pred.proba && (
        <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap', marginBottom: '1rem' }}>
          {Object.entries(pred.proba).map(([cls, prob]) => (
            <ProbBar key={cls} label={cls} prob={prob} color={LABEL_COLOR[cls]} />
          ))}
          {pred.device_error_flag && pred.clinical_proba && (
            <div style={{ background: '#1e293b', borderRadius: 10, padding: '0.75rem 1rem', flex: '1 1 200px', borderLeft: '3px solid #a78bfa' }}>
              <p style={{ fontSize: 11, color: '#94a3b8', marginBottom: 6, textTransform: 'uppercase', letterSpacing: 1 }}>Clinical Risk (sensor fault)</p>
              <p style={{ fontSize: 13, color: '#e2e8f0' }}>
                Normal <b style={{ color: '#22c55e' }}>{(pred.clinical_proba.normal * 100).toFixed(0)}%</b>
                &nbsp;·&nbsp;
                Critical <b style={{ color: '#ef4444' }}>{(pred.clinical_proba.critical * 100).toFixed(0)}%</b>
              </p>
              <p style={{ fontSize: 11, color: '#64748b', marginTop: 4 }}>
                Underlying risk: <b style={{ color: LABEL_COLOR[pred.clinical_risk] }}>{pred.clinical_risk?.toUpperCase()}</b>
              </p>
            </div>
          )}
        </div>
      )}

      {/* Model pipeline info */}
      {pred.models_used && (
        <div style={{ display: 'flex', gap: '0.5rem', marginBottom: '1rem', flexWrap: 'wrap' }}>
          {Object.entries(pred.models_used).map(([m, used]) => (
            <span key={m} style={{
              fontSize: 11, padding: '3px 8px', borderRadius: 4,
              background: used ? '#14532d' : '#1e293b',
              color:      used ? '#86efac' : '#475569',
              border:     `1px solid ${used ? '#166534' : '#334155'}`,
            }}>
              {m.replace('_', ' ')}
            </span>
          ))}
        </div>
      )}

      {/* Time-series chart */}
      <VitalChart history={history} />
    </div>
  );
}

function ProbBar({ label, prob, color }) {
  return (
    <div style={{ background: '#1e293b', borderRadius: 10, padding: '0.75rem 1rem', flex: '1 1 140px' }}>
      <p style={{ fontSize: 11, color: '#64748b', marginBottom: 6, textTransform: 'uppercase', letterSpacing: 1 }}>
        {label.replace('_', ' ')}
      </p>
      <div style={{ background: '#0f172a', borderRadius: 4, height: 6, marginBottom: 4 }}>
        <div style={{ width: `${(prob * 100).toFixed(0)}%`, height: '100%', background: color, borderRadius: 4, transition: 'width 0.4s ease' }} />
      </div>
      <p style={{ fontSize: 18, fontWeight: 700, color }}>{(prob * 100).toFixed(1)}%</p>
    </div>
  );
}

function Centered({ children, style }) {
  return <div style={{ textAlign: 'center', marginTop: 100, color: '#475569', ...style }}>{children}</div>;
}
