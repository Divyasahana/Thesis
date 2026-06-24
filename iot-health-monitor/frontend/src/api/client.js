const BASE = import.meta.env.VITE_API_URL || '/api';

async function apiFetch(path) {
  const res = await fetch(`${BASE}${path}`);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.error || `HTTP ${res.status}`);
  }
  return res.json();
}

export const fetchLatest = (deviceId = 'ESP32-001') =>
  apiFetch(`/data/latest?deviceId=${encodeURIComponent(deviceId)}`);

export const fetchHistory = (deviceId = 'ESP32-001', limit = 60) =>
  apiFetch(`/data?deviceId=${encodeURIComponent(deviceId)}&limit=${limit}`)
    .then(r => r.data);

export const fetchStats = (deviceId) =>
  apiFetch(`/analytics/stats${deviceId ? `?deviceId=${encodeURIComponent(deviceId)}` : ''}`);

export const fetchAnomalies = (deviceId, limit = 50) =>
  apiFetch(`/analytics/anomalies?limit=${limit}${deviceId ? `&deviceId=${encodeURIComponent(deviceId)}` : ''}`)
    .then(r => r.data);

export const fetchBlockchainRecords = () =>
  apiFetch('/blockchain/records').then(r => r.data);

export const fetchPendingAlerts = () =>
  apiFetch('/blockchain/alerts/pending').then(r => r.data);
