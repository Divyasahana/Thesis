import { useState, useEffect, useCallback } from 'react';
import { fetchLatest, fetchHistory } from '../api/client.js';

const POLL_MS = 5000; // match ESP32 send rate

export function useVitals(deviceId = 'ESP32-001') {
  const [latest,  setLatest]  = useState(null);
  const [history, setHistory] = useState([]);
  const [error,   setError]   = useState(null);
  const [loading, setLoading] = useState(true);

  const refresh = useCallback(async () => {
    try {
      const [lat, hist] = await Promise.all([
        fetchLatest(deviceId),
        fetchHistory(deviceId, 60),
      ]);
      setLatest(lat);
      // API returns newest-first; reverse so chart reads left-to-right
      setHistory([...hist].reverse());
      setError(null);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, [deviceId]);

  useEffect(() => {
    refresh();
    const timer = setInterval(refresh, POLL_MS);
    return () => clearInterval(timer);
  }, [refresh]);

  return { latest, history, error, loading, refresh };
}
