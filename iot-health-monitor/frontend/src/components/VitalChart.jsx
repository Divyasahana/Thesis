import {
  LineChart, Line, XAxis, YAxis, CartesianGrid,
  Tooltip, Legend, ResponsiveContainer, ReferenceLine,
} from 'recharts';

const fmtTime = iso => new Date(iso).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });

const TIP = {
  contentStyle: { background: '#1e293b', border: '1px solid #334155', borderRadius: 6 },
  labelStyle:   { color: '#94a3b8', fontSize: 12 },
};

export default function VitalChart({ history }) {
  if (!history.length) {
    return <div style={{ background: '#1e293b', borderRadius: 12, padding: '2rem', textAlign: 'center', color: '#475569' }}>Waiting for data…</div>;
  }

  const data = history.map(r => ({
    time:     fmtTime(r.createdAt),
    HR:       r.HR,
    Temp:     parseFloat(r.Temp?.toFixed(1)),
    SpO2:     r.SpO2,
    RespRate: r.RespRate,
  }));

  return (
    <div style={{ background: '#1e293b', borderRadius: 12, padding: '1.5rem', marginTop: '1rem' }}>
      <p style={{ fontWeight: 600, color: '#64748b', fontSize: 12, textTransform: 'uppercase', letterSpacing: 1, marginBottom: '1rem' }}>
        Time-Series — last {history.length} readings
      </p>

      <ResponsiveContainer width="100%" height={300}>
        <LineChart data={data} margin={{ top: 4, right: 24, bottom: 4, left: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#1e3a5f" />

          <XAxis dataKey="time" stroke="#475569" tick={{ fontSize: 10, fill: '#64748b' }} interval="preserveStartEnd" />

          {/* Left: HR */}
          <YAxis yAxisId="hr"   domain={[20, 180]} stroke="#38bdf8" tick={{ fontSize: 10, fill: '#38bdf8' }} width={30} />
          {/* Right: Temp */}
          <YAxis yAxisId="temp" domain={[35, 42]}  stroke="#f59e0b" tick={{ fontSize: 10, fill: '#f59e0b' }} orientation="right" width={30} tickFormatter={v => `${v}°`} />

          <Tooltip {...TIP} />
          <Legend wrapperStyle={{ fontSize: 12, color: '#94a3b8' }} />

          {/* Clinical reference lines */}
          <ReferenceLine yAxisId="hr"   y={100} stroke="#38bdf8" strokeDasharray="4 3" />
          <ReferenceLine yAxisId="temp" y={38}  stroke="#f59e0b" strokeDasharray="4 3" />

          <Line yAxisId="hr"   type="monotone" dataKey="HR"       name="HR (BPM)"  stroke="#38bdf8" dot={false} strokeWidth={2} />
          <Line yAxisId="temp" type="monotone" dataKey="Temp"     name="Temp (°C)" stroke="#f59e0b" dot={false} strokeWidth={2} />
          <Line yAxisId="hr"   type="monotone" dataKey="SpO2"     name="SpO2 (%)"  stroke="#22c55e" dot={false} strokeWidth={1.5} strokeDasharray="4 2" />
          <Line yAxisId="hr"   type="monotone" dataKey="RespRate" name="RespRate"  stroke="#a78bfa" dot={false} strokeWidth={1.5} strokeDasharray="4 2" />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
