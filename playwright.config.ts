import {defineConfig} from '@playwright/test';
import {resolve} from 'node:path';
export default defineConfig({
 testDir:'./e2e',workers:1,timeout:120000,reporter:[['list'],['json',{outputFile:'validation/browser.json'}]],
 use:{baseURL:'http://127.0.0.1:8975',channel:process.platform==='win32'?'msedge':'chromium',headless:true},
 webServer:{command:process.platform==='win32'?'.venv\\Scripts\\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8975':'.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8975',url:'http://127.0.0.1:8975/api/health',env:{PHYTO_DATA_DIR:resolve('validation','browser-workspace-'+Date.now()),DATABASE_URL:''},reuseExistingServer:false}
})
