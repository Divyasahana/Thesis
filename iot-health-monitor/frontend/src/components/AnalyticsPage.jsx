import { useState, useEffect } from 'react';
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  PieChart, Pie, Cell, Legend, ResponsiveContainer,
  ScatterChart, Scatter, ZAxis,
} from 'recharts';
import { fetchStats, fetchAnomalies } from '../api/client.js';

const DEVICE_ID = 'ESP32-SIM-01';

const LABEL_COLOR = {
  normal:       '#22c55e',
  critical:     '#ef4444',
  device_error: '#f59e0b',
};

function StatCard({ label, value, sub, color = '#38bdf8' }) {
  return (
    <div style={{ background: '#1e293b', borderRadius: 10, padding: '1.25rem 1.5rem', flex: '1 1 140px', borderTop: '3px solid ' + color }}>
      <p style={{ fontSize: 11, color: '#64748b', textTransform: 'uppercase', letterSpacing: 1 }}>{label}</p>
      <p style={{ fontSize: 36, fontWeight: 700, color, marginTop: 4 }}>{value ?? '—'}</p>
      {sub && <p style={{ fontSize: 12, color: '#475569', marginTop: 2 }}>{sub}</p>}
    </div>
  );
}

export default function AnalyticsPage() {
  const [stats,     setStats]     = useState(null);
  const [anomalies, setAnomalies] = useState([]);
  const [loading,   setLoading]   = useState(true);
  const [error,     setError]     = useState(null);

  useEffect(() => {
    async function load() {
      try {
        const [s, a] = await Promise.all([
          fetchStats(DEVICE_ID),
          fetchAnomalies(DEVICE_ID, 100),
        ]);
        setStats(s);
        setAnomalies([...a].reverse());
      } catch (e) { setError(e.message); }
      finally     { setLoading(false); }
    }
    load();
    const t = setInterval(load, 10000);
    return () => clearInterval(t);
  }, []);

  if (loading) return <Centered>Loading analytics…</Centered>;
  if (error)   return <Centered style={{ color: '#ef4444' }}>Error: {error}</Centered>;

  const alertTotal    = (stats.critical ?? 0) + (stats.device_error ?? 0);
  const anomalyRate   = stats.total ? ((alertTotal / stats.total) * 100).toFixed(1) : 0;

  // Pie chart — 3 classes
  const pieData = [
    { name: 'Normal',       value: stats.normal       ?? 0 },
    { name: 'Critical',     value: stats.critical     ?? 0 },
    { name: 'Device Error', value: stats.device_error ?? 0 },
  ].filter(d => d.value > 0);

  const pieColors = ['#22c55e', '#ef4444', '#f59e0b'];

  // Label bar chart
  const barData = (stats.labelBreakdown ?? []).map(l => ({
    label: l.label.replace('_', ' '),
    count: l.count,
    color: LABEL_COLOR[l.label] ?? '#94a3b8',
  }));

  // Scatter: HR vs Temp for anomalies (null-safe)
  const scatterData = anomalies
    .filter(r => r.HR != null && r.Temp != null)
    .map(r => ({ hr: r.HR, temp: r.Temp, label: r.prediction?.label }));

  return (
    <div style={{ maxWidth: 960, margin: '0 auto', padding: '2rem 1rem' }}>

      <h2 style={{ fontSize: 18, fontWeight: 700, marginBottom: '1.5rem', color: '#f1f5f9' }}>
        Anomaly Analytics
      </h2>

      {/* Stat cards */}
      <div style={{ display: 'flex', gap: '1rem', flexWrap: 'wrap', marginBottom: '2rem' }}>
        <StatCard label="Total Readings" value={stats.total}         color="#38bdf8" />
        <StatCard label="Normal"         value={stats.normal}        color="#22c55e" />
        <StatCard label="Critical"       value={stats.critical}      color="#ef4444" sub={anomalyRate + '% alert rate'} />
        <StatCard label="Device Error"   value={stats.device_error}  color="#f59e0b" />
        <StatCard label="Last 24 h"      value={stats.last24h}       color="#a78bfa" />
      </div>

      {/* Pie + Bar */}
      <div style={{ display: 'flex', gap: '1.5rem', flexWrap: 'wrap', marginBottom: '2rem' }}>

        <div style={{ background: '#1e293b', borderRadius: 12, padding: '1.5rem', flex: '1 1 260px' }}>
          <p style={sTitle}>Prediction Split</p>
          {pieData.length === 0
            ? <Empty>No data yet</Empty>
            : (
              <ResponsiveContainer width="100%" height={220}>
                <PieChart>
                  <Pie data={pieData} dataKey="value" cx="50%" cy="50%" outerRadius={80}
                    label={({ name, percent }) => name + ' ' + (percent * 100).toFixed(0) + '%'}>
                    {pieData.map((_, i) => <Cell key={i} fill={pieColors[i]} />)}
                  </Pie>
                  <Tooltip contentStyle={{ background: '#0f172a', border: '1px solid #334155' }} />
                </PieChart>
              </ResponsiveContainer>
            )
          }
        </div>

        <div style={{ background: '#1e293b', borderRadius: 12, padding: '1.5rem', flex: '1 1 260px' }}>
          <p style={sTitle}>Label Counts</p>
          {barData.length === 0
            ? <Empty>No data yet</Empty>
            : (
              <ResponsiveContainer width="100%" height={220}>
                <BarChart data={barData} margin={{ top: 8, right: 8, left: -20, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
                  <XAxis dataKey="label" stroke="#475569" tick={{ fontSize: 12, fill: '#94a3b8' }} />
                  <YAxis stroke="#475569" tick={{ fontSize: 12, fill: '#94a3b8' }} />
                  <Tooltip contentStyle={{ background: '#0f172a', border: '1px solid #334155' }} />
                  <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                    {barData.map((d, i) => (
                      <Cell key={i} fill={d.color} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            )
          }
        </div>
      </div>

      {/* Scatter: HR vs Temp */}
      <div style={{ background: '#1e293b', borderRadius: 12, padding: '1.5rem', marginBottom: '2rem' }}>
        <p style={sTitle}>Anomaly Cluster — HR vs Temperature</p>
        <p style={{ fontSize: 12, color: '#475569', marginBottom: '1rem' }}>
          Each dot is a critical or device_error reading. Clusters reveal the anomaly pattern.
        </p>
        {scatterData.length === 0
          ? <Empty>No anomalies yet — system is healthy</Empty>
          : (
            <ResponsiveContainer width="100%" height={260}>
              <ScatterChart margin={{ top: 4, right: 24, bottom: 20, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
                <XAxis dataKey="temp" name="Temp" unit="°C" stroke="#475569" tick={{ fontSize: 11, fill: '#94a3b8' }}
                  label={{ value: 'Temperature (°C)', position: 'insideBottom', offset: -12, fill: '#64748b', fontSize: 12 }} />
                <YAxis dataKey="hr" name="HR" unit=" bpm" stroke="#475569" tick={{ fontSize: 11, fill: '#94a3b8' }}
                  label={{ value: 'HR (BPM)', angle: -90, position: 'insideLeft', fill: '#64748b', fontSize: 12 }} />
                <ZAxis range={[40, 40]} />
                <Tooltip cursor={{ strokeDasharray: '3 3' }}
                  contentStyle={{ background: '#0f172a', border: '1px solid #334155' }}
                  formatter={(val, name) => [val, name]} />
                <Scatter data={scatterData} fill="#ef4444" opacity={0.7} />
              </ScatterChart>
            </ResponsiveContainer>
          )
        }
      </div>

      {/* Recent anomalies table */}
      <div style={{ background: '#1e293b', borderRadius: 12, padding: '1.5rem' }}>
        <p style={sTitle}>Recent Anomalies</p>
        {anomalies.length === 0
          ? <Empty>No anomalies detected</Empty>
          : (
            <div style={{ overflowX: 'auto' }}>
              <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 13 }}>
                <thead>
                  <tr style={{ color: '#64748b', textAlign: 'left' }}>
                    {['Time', 'HR', 'Temp', 'SpO2', 'RespRate', 'Label', 'Confidence'].map(h => (
                      <th key={h} style={{ padding: '8px 12px', borderBottom: '1px solid #334155', fontWeight: 500 }}>{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {[...anomalies].reverse().slice(0, 20).map(r => {
                    const label = r.prediction?.label ?? 'unknown';
                    const color = LABEL_COLOR[label] ?? '#94a3b8';
                    return (
                      <tr key={r._id} style={{ borderBottom: '1px solid #1e293b' }}>
                        <td style={td}>{new Date(r.createdAt).toLocaleTimeString()}</td>
                        <td style={{ ...td, color: (r.HR  ?? 0) > 100 || (r.HR ?? 0) < 50 ? '#f87171' : '#e2e8f0' }}>{r.HR ?? '—'}</td>
                        <td style={{ ...td, color: (r.Temp ?? 0) > 38 || (r.Temp ?? 0) < 36 ? '#f87171' : '#e2e8f0' }}>{r.Temp != null ? r.Temp.toFixed(1) : '—'}</td>
                        <td style={{ ...td, color: (r.SpO2 ?? 100) < 95 ? '#f87171' : '#e2e8f0' }}>{r.SpO2 ?? '—'}</td>
                        <td style={td}>{r.RespRate ?? '—'}</td>
                        <td style={{ padding: '8px 12px' }}>
                          <span style={{ background: color + '22', color, border: '1px solid ' + color, borderRadius: 4, padding: '2px 8px', fontSize: 11 }}>
                            {label.replace('_', ' ')}
                          </span>
                        </td>
                        <td style={{ ...td, color: '#94a3b8' }}>
                          {r.prediction?.confidence != null ? (r.prediction.confidence * 100).toFixed(0) + '%' : '—'}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )
        }
      </div>
    </div>
  );
}

const sTitle = { fontWeight: 600, color: '#94a3b8', fontSize: 12, textTransform: 'uppercase', letterSpacing: 1, marginBottom: '1rem' };
const td     = { padding: '8px 12px', color: '#e2e8f0' };

function Centered({ children, style }) {
  return <div style={{ textAlign: 'center', marginTop: 80, color: '#475569', ...style }}>{children}</div>;
}
function Empty({ children }) {
  return <p style={{ color: '#475569', fontSize: 13, textAlign: 'center', padding: '2rem 0' }}>{children}</p>;
}
