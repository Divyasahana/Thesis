import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      // Forward /api/* to the Express backend during development
      '/api': {
        target:      'http://127.0.0.1:3000',
        changeOrigin: true,
      },
    },
  },
});
