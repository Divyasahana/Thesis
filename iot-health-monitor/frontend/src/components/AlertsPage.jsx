import { useState, useEffect, useRef } from 'react';
import { fetchPendingAlerts } from '../api/client.js';

const LABEL_COLOR = { critical: '#ef4444', device_error: '#f59e0b' };

function Countdown({ secondsRemaining, overdue }) {
  const [secs, setSecs] = useState(secondsRemaining);

  useEffect(() => {
    setSecs(secondsRemaining);
    if (secondsRemaining <= 0) return;
    const t = setInterval(() => setSecs(s => Math.max(0, s - 1)), 1000);
    return () => clearInterval(t);
  }, [secondsRemaining]);

  if (overdue || secs <= 0) {
    return <span style={{ color: '#ef4444', fontWeight: 700 }}>OVERDUE — escalate now</span>;
  }
  const m = Math.floor(secs / 60);
  const s = secs % 60;
  const color = secs < 120 ? '#f87171' : secs < 300 ? '#f59e0b' : '#86efac';
  return (
    <span style={{ color, fontWeight: 600, fontFamily: 'monospace', fontSize: 16 }}>
      {String(m).padStart(2, '0')}:{String(s).padStart(2, '0')}
    </span>
  );
}

export default function AlertsPage() {
  const [alerts,  setAlerts]  = useState([]);
  const [loading, setLoading] = useState(true);
  const [error,   setError]   = useState(null);
  const prevCount = useRef(0);

  async function load() {
    try {
      const data = await fetchPendingAlerts();
      if (data.length > prevCount.current && prevCount.current > 0) {
        // New alert arrived — flash the page title
        document.title = '⚠ NEW ALERT — Health Monitor';
        setTimeout(() => { document.title = 'Health Monitor'; }, 5000);
      }
      prevCount.current = data.length;
      setAlerts(data);
    } catch (e) { setError(e.message); }
    finally     { setLoading(false); }
  }

  useEffect(() => {
    load();
    const t = setInterval(load, 8000);
    return () => clearInterval(t);
  }, []);

  if (loading) return <Centered>Loading alerts…</Centered>;
  if (error)   return <Centered style={{ color: '#ef4444' }}>Error: {error}</Centered>;

  return (
    <div style={{ maxWidth: 960, margin: '0 auto', padding: '2rem 1rem' }}>

      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1.5rem', flexWrap: 'wrap', gap: 8 }}>
        <div>
          <h2 style={{ fontSize: 18, fontWeight: 700, color: '#f1f5f9' }}>
            Critical Alert Queue
          </h2>
          <p style={{ fontSize: 12, color: '#475569', marginTop: 2 }}>
            On-chain alerts requiring acknowledgment within 15 minutes.
            Unacknowledged alerts can be escalated by anyone after the window expires.
          </p>
        </div>
        <span style={{
          background: alerts.length > 0 ? '#450a0a' : '#14532d',
          color:      alerts.length > 0 ? '#fca5a5' : '#86efac',
          border:     '1px solid ' + (alerts.length > 0 ? '#dc2626' : '#16a34a'),
          borderRadius: 99, padding: '4px 14px', fontSize: 13, fontWeight: 700,
        }}>
          {alerts.length} pending
        </span>
      </div>

      {alerts.length === 0 ? (
        <div style={{ background: '#1e293b', borderRadius: 12, padding: '3rem', textAlign: 'center' }}>
          <p style={{ fontSize: 32, marginBottom: 8 }}>✓</p>
          <p style={{ color: '#22c55e', fontWeight: 600 }}>No pending alerts</p>
          <p style={{ color: '#475569', fontSize: 13, marginTop: 4 }}>All critical events have been acknowledged.</p>
        </div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
          {alerts.map(alert => {
            const color = LABEL_COLOR[alert.label] ?? '#94a3b8';
            return (
              <div key={alert.id} style={{
                background:   '#1e293b',
                borderRadius: 12,
                border:       '1px solid ' + color,
                padding:      '1.25rem 1.5rem',
              }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8, marginBottom: '1rem' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
                    <span style={{ background: color + '22', color, border: '1px solid ' + color, borderRadius: 6, padding: '3px 10px', fontWeight: 700, fontSize: 13 }}>
                      {alert.label.replace('_', ' ').toUpperCase()}
                    </span>
                    <span style={{ color: '#94a3b8', fontSize: 13 }}>Alert #{alert.id}</span>
                    <span style={{ color: '#64748b', fontSize: 12 }}>{alert.deviceId}</span>
                  </div>
                  <div style={{ textAlign: 'right' }}>
                    <p style={{ fontSize: 11, color: '#64748b', marginBottom: 2 }}>ACK window remaining</p>
                    <Countdown secondsRemaining={alert.secondsRemaining} overdue={alert.overdue} />
                  </div>
                </div>

                {/* Vitals at time of alert */}
                <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap', marginBottom: '1rem' }}>
                  {[
                    { label: 'HR',       value: alert.hr + ' bpm',   warn: alert.hr > 100 || alert.hr < 50 },
                    { label: 'Temp',     value: alert.temp.toFixed(1) + '°C', warn: alert.temp > 38 },
                    { label: 'SpO2',     value: alert.spo2 + '%',    warn: alert.spo2 < 95 },
                    { label: 'RespRate', value: alert.respRate + ' br/min', warn: alert.respRate > 25 },
                    { label: 'Confidence', value: (alert.confidence * 100).toFixed(0) + '%', warn: false },
                  ].map(v => (
                    <div key={v.label} style={{ background: '#0f172a', borderRadius: 8, padding: '0.5rem 0.75rem', minWidth: 80 }}>
                      <p style={{ fontSize: 10, color: '#64748b', textTransform: 'uppercase' }}>{v.label}</p>
                      <p style={{ fontSize: 18, fontWeight: 700, color: v.warn ? '#f87171' : '#e2e8f0' }}>{v.value}</p>
                    </div>
                  ))}
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
                  <p style={{ fontSize: 12, color: '#475569' }}>
                    Raised: {new Date(alert.raisedAt).toLocaleString()}
                  </p>
                  <div style={{ display: 'flex', gap: 8 }}>
                    {alert.overdue && (
                      <p style={{ fontSize: 12, color: '#f59e0b', padding: '6px 12px' }}>
                        Call <code style={{ background: '#1e293b', padding: '2px 6px', borderRadius: 4 }}>escalateAlert({alert.id})</code> on-chain
                      </p>
                    )}
                    <p style={{ fontSize: 12, color: '#475569', padding: '6px 12px' }}>
                      Call <code style={{ background: '#0f172a', padding: '2px 6px', borderRadius: 4 }}>acknowledgeAlert({alert.id})</code> on-chain to ACK
                    </p>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* How ACK works */}
      <div style={{ marginTop: '2rem', background: '#1e293b', borderRadius: 12, padding: '1.5rem' }}>
        <p style={{ fontWeight: 600, color: '#64748b', fontSize: 12, textTransform: 'uppercase', letterSpacing: 1, marginBottom: '1rem' }}>Alert Lifecycle</p>
        <div style={{ display: 'flex', gap: '1rem', flexWrap: 'wrap' }}>
          {[
            ['1. ML Fires',     'critical/device_error prediction → backend immediately calls raiseAlert() on-chain'],
            ['2. On-chain',     'Alert stored with vitals, timestamp, device ID — immutable, tamper-proof'],
            ['3. ACK Window',   'Clinician has 15 min to call acknowledgeAlert(id) — records WHO and WHEN'],
            ['4. Escalation',   'If not ACKed in 15 min → anyone calls escalateAlert(id) → AlertEscalated event fires'],
            ['5. Audit Trail',  'Full history on Polygonscan — legally defensible proof of response times'],
          ].map(([title, desc]) => (
            <div key={title} style={{ flex: '1 1 160px', borderLeft: '3px solid #334155', paddingLeft: '0.75rem' }}>
              <p style={{ color: '#38bdf8', fontWeight: 600, fontSize: 13 }}>{title}</p>
              <p style={{ color: '#64748b', fontSize: 12, marginTop: 4 }}>{desc}</p>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

function Centered({ children, style }) {
  return <div style={{ textAlign: 'center', marginTop: 80, color: '#475569', ...style }}>{children}</div>;
}
