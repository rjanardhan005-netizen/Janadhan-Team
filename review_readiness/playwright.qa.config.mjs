import { defineConfig } from '@playwright/test';
import { resolve } from 'node:path';

export default defineConfig({
  testDir: '../e2e',
  workers: 1,
  timeout: 120000,
  reporter: [['list'], ['json', { outputFile: 'logs/playwright_results.json' }]],
  use: {
    baseURL: 'http://127.0.0.1:8975',
    browserName: 'chromium',
    headless: true,
    screenshot: 'on',
  },
  webServer: {
    command: process.platform === 'win32'
      ? '.venv_gpu\\Scripts\\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8975'
      : '.venv_gpu/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8975',
    cwd: '..',
    url: 'http://127.0.0.1:8975/api/health',
    env: {
      PHYTO_DATA_DIR: resolve('validation', 'qa-browser-workspace-' + Date.now()),
      DATABASE_URL: '',
    },
    reuseExistingServer: false,
  },
});
