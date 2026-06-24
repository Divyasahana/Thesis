import { useState, useEffect } from 'react';
import { fetchBlockchainRecords } from '../api/client.js';

const LABEL_COLOR = { normal: '#22c55e', critical: '#ef4444', device_error: '#f59e0b' };

export default function BlockchainPage() {
  const [records, setRecords] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error,   setError]   = useState(null);

  useEffect(() => {
    async function load() {
      try   { setRecords(await fetchBlockchainRecords()); }
      catch (e) { setError(e.message); }
      finally   { setLoading(false); }
    }
    load();
    const t = setInterval(load, 15000);
    return () => clearInterval(t);
  }, []);

  if (loading) return <Centered>Loading blockchain records…</Centered>;
  if (error)   return <Centered style={{ color: '#ef4444' }}>Error: {error}</Centered>;

  const alertBatches = records.filter(r => r.hasAlert).length;
  const cleanBatches = records.filter(r => !r.hasAlert).length;
  const totalReadings = records.reduce((s, r) => s + r.readingCount, 0);

  return (
    <div style={{ maxWidth: 960, margin: '0 auto', padding: '2rem 1rem' }}>

      <div style={{ marginBottom: '1.5rem' }}>
        <h2 style={{ fontSize: 18, fontWeight: 700, color: '#f1f5f9' }}>Blockchain Records</h2>
        <p style={{ fontSize: 13, color: '#475569', marginTop: 4 }}>
          Every <span style={{ color: '#38bdf8' }}>10 readings</span> are SHA-256 hashed
          and stored on <span style={{ color: '#a78bfa' }}>Polygon Amoy</span>. Raw data never touches the chain.
        </p>
      </div>

      {/* Summary cards */}
      <div style={{ display: 'flex', gap: '1rem', flexWrap: 'wrap', marginBottom: '2rem' }}>
        <MiniCard label="Total Batches"   value={records.length} color="#38bdf8" />
        <MiniCard label="Alert Batches"   value={alertBatches}   color="#ef4444" />
        <MiniCard label="Clean Batches"   value={cleanBatches}   color="#22c55e" />
        <MiniCard label="Total Readings"  value={totalReadings}  color="#a78bfa" />
      </div>

      {records.length === 0 ? (
        <div style={{ background: '#1e293b', borderRadius: 12, padding: '3rem', textAlign: 'center', color: '#475569' }}>
          No batches committed yet. Send at least 10 readings via the simulator.
        </div>
      ) : (
        <div style={{ background: '#1e293b', borderRadius: 12, overflowX: 'auto' }}>
          <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 13 }}>
            <thead>
              <tr style={{ color: '#64748b', textAlign: 'left', borderBottom: '1px solid #334155' }}>
                {['Status', 'Time', 'Readings', 'Avg Temp', 'Avg HR', 'Labels', 'TX Hash'].map(h => (
                  <th key={h} style={{ padding: '12px 14px', fontWeight: 500 }}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {records.map(r => (
                <tr key={r.batchId} style={{ borderBottom: '1px solid #0f172a' }}>

                  <td style={{ padding: '12px 14px' }}>
                    <span style={{
                      display: 'inline-block', width: 9, height: 9,
                      borderRadius: '50%', background: r.hasAlert ? '#ef4444' : '#22c55e',
                      marginRight: 6,
                    }} />
                    <span style={{ color: r.hasAlert ? '#f87171' : '#86efac', fontWeight: 600 }}>
                      {r.hasAlert ? 'Alert' : 'Clean'}
                    </span>
                  </td>

                  <td style={td}>{new Date(r.lastReading).toLocaleString()}</td>
                  <td style={td}>{r.readingCount}</td>

                  {/* Safe toFixed — null check */}
                  <td style={{ ...td, color: (r.avgTemp ?? 0) > 38 ? '#f87171' : '#e2e8f0' }}>
                    {r.avgTemp != null ? r.avgTemp.toFixed(1) + ' °C' : '—'}
                  </td>
                  <td style={{ ...td, color: (r.avgHR ?? 0) > 100 ? '#f87171' : '#e2e8f0' }}>
                    {r.avgHR != null ? r.avgHR : '—'}
                  </td>

                  <td style={{ padding: '12px 14px' }}>
                    {(r.labels ?? []).map(l => (
                      <span key={l} style={{
                        background: (LABEL_COLOR[l] ?? '#334155') + '22',
                        color:       LABEL_COLOR[l] ?? '#94a3b8',
                        border:     '1px solid ' + (LABEL_COLOR[l] ?? '#334155'),
                        borderRadius: 4, padding: '2px 6px', fontSize: 11, marginRight: 4,
                      }}>{l.replace('_', ' ')}</span>
                    ))}
                  </td>

                  <td style={{ padding: '12px 14px' }}>
                    {r.txHash ? (
                      <a href={r.polygonscan} target="_blank" rel="noopener noreferrer"
                        style={{ color: '#818cf8', textDecoration: 'none', fontFamily: 'monospace', fontSize: 12 }}
                        title={r.txHash}>
                        {r.txHash.slice(0, 10) + '…' + r.txHash.slice(-6)}
                      </a>
                    ) : (
                      <span style={{ color: '#334155' }}>disabled</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* How it works */}
      <div style={{ marginTop: '2rem', background: '#1e293b', borderRadius: 12, padding: '1.5rem' }}>
        <p style={{ fontWeight: 600, color: '#64748b', fontSize: 12, textTransform: 'uppercase', letterSpacing: 1, marginBottom: '1rem' }}>How it works</p>
        <div style={{ display: 'flex', gap: '1rem', flexWrap: 'wrap' }}>
          {[
            ['1. Collect',  'ESP32 sends HR, Temp, SpO2, RespRate every 5s → stored in MongoDB'],
            ['2. Batch',    'Every 10 readings are grouped into a batch'],
            ['3. Hash',     'Batch is serialised to JSON and SHA-256 hashed'],
            ['4. On-chain', 'Hash + alert flag stored in HealthMonitor.sol on Polygon Amoy'],
            ['5. Verify',   'Re-hash the MongoDB data and compare with on-chain hash to prove integrity'],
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

function MiniCard({ label, value, color }) {
  return (
    <div style={{ background: '#1e293b', borderRadius: 10, padding: '1rem 1.25rem', flex: '1 1 120px', borderTop: '3px solid ' + color }}>
      <p style={{ fontSize: 11, color: '#64748b', textTransform: 'uppercase', letterSpacing: 1 }}>{label}</p>
      <p style={{ fontSize: 30, fontWeight: 700, color, marginTop: 4 }}>{value}</p>
    </div>
  );
}

function Centered({ children, style }) {
  return <div style={{ textAlign: 'center', marginTop: 80, color: '#475569', ...style }}>{children}</div>;
}

const td = { padding: '12px 14px', color: '#e2e8f0' };
