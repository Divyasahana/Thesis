import { useState } from 'react';
import Dashboard      from './components/Dashboard.jsx';
import AnalyticsPage  from './components/AnalyticsPage.jsx';
import AlertsPage     from './components/AlertsPage.jsx';
import BlockchainPage from './components/BlockchainPage.jsx';

const TABS = [
  { id: 'dashboard',  label: 'Live' },
  { id: 'analytics',  label: 'Analytics' },
  { id: 'alerts',     label: 'Alerts', badge: true },
  { id: 'blockchain', label: 'Blockchain' },
];

export default function App() {
  const [active, setActive] = useState('dashboard');

  return (
    <>
      <style>{`@keyframes spin { to { transform: rotate(360deg); } }`}</style>

      <nav style={{
        background: '#0f172a', borderBottom: '1px solid #1e293b',
        padding: '0 1rem', display: 'flex', alignItems: 'center',
        gap: '0.25rem', position: 'sticky', top: 0, zIndex: 10,
      }}>
        <span style={{ color: '#38bdf8', fontWeight: 700, fontSize: 15, marginRight: '1.5rem', padding: '1rem 0' }}>
          HealthMonitor
        </span>
        {TABS.map(tab => (
          <button key={tab.id} onClick={() => setActive(tab.id)} style={{
            background: 'none', border: 'none', padding: '1rem 1rem',
            cursor: 'pointer', fontSize: 13,
            fontWeight:  active === tab.id ? 600 : 400,
            color:       active === tab.id ? '#f1f5f9' : '#475569',
            borderBottom: active === tab.id ? '2px solid #38bdf8' : '2px solid transparent',
          }}>
            {tab.label}
          </button>
        ))}
      </nav>

      <main>
        {active === 'dashboard'  && <Dashboard />}
        {active === 'analytics'  && <AnalyticsPage />}
        {active === 'alerts'     && <AlertsPage />}
        {active === 'blockchain' && <BlockchainPage />}
      </main>
    </>
  );
}
