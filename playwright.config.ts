import {defineConfig} from '@playwright/test';
import {existsSync} from 'node:fs';
import {resolve} from 'node:path';

const isWin=process.platform==='win32';
const hasEdge=isWin&&[
 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
 'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
 process.env.LOCALAPPDATA?resolve(process.env.LOCALAPPDATA,'Microsoft\\Edge\\Application\\msedge.exe'):''
].some(p=>Boolean(p)&&existsSync(p));

const pyCmd=isWin
 ?(existsSync(resolve('.venv_gpu','Scripts','python.exe'))?'.venv_gpu\\Scripts\\python.exe':'.venv\\Scripts\\python.exe')
 :(existsSync(resolve('.venv_gpu','bin','python'))?'.venv_gpu/bin/python':'.venv/bin/python');

export default defineConfig({
 testDir:'./e2e',
 workers:1,
 timeout:120000,
 reporter:[['list'],['json',{outputFile:'validation/browser.json'}]],
 use:{
  baseURL:'http://127.0.0.1:8975',
  ...(hasEdge?{channel:'msedge'}:{browserName:'chromium'}),
  headless:true
 },
 webServer:{
  command:`${pyCmd} -m uvicorn backend.main:app --host 127.0.0.1 --port 8975`,
  url:'http://127.0.0.1:8975/api/health',
  env:{PHYTO_DATA_DIR:resolve('validation','browser-workspace-'+Date.now()),DATABASE_URL:''},
  reuseExistingServer:false
 }
});
