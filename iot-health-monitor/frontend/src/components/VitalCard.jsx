const STATUS_COLOR = {
  normal:   '#22c55e',
  abnormal: '#ef4444',
  unknown:  '#94a3b8',
};

/**
 * @param {{ label: string, value: string|number, unit: string, status: string }} props
 */
export default function VitalCard({ label, value, unit, status = 'unknown' }) {
  const color = STATUS_COLOR[status] ?? STATUS_COLOR.unknown;

  return (
    <div style={{
      background:   '#1e293b',
      borderRadius: 12,
      padding:      '1.5rem 1.75rem',
      flex:         '1 1 180px',
      borderLeft:   `4px solid ${color}`,
      minWidth:     160,
    }}>
      <p style={{ fontSize: 12, color: '#64748b', textTransform: 'uppercase', letterSpacing: 1, marginBottom: 8 }}>
        {label}
      </p>
      <p style={{ fontSize: 40, fontWeight: 700, color, lineHeight: 1 }}>
        {value !== null && value !== undefined ? value : '—'}
      </p>
      {unit && (
        <p style={{ fontSize: 14, color: '#94a3b8', marginTop: 4 }}>{unit}</p>
      )}
    </div>
  );
}
