import {test,expect} from '@playwright/test';
import AxeBuilder from '@axe-core/playwright';

test('Non-LLM diagnosis pipeline UI, disabled LLM/AKM indicators, and accessibility',async({page})=>{
 const faults:string[]=[];
 page.on('pageerror',e=>{faults.push(e.message);console.error('PAGEERROR:',e.message);});
 page.on('console',m=>{if(m.type()==='error')console.error('CONSOLE_ERROR:',m.text());});
 const email='pipeline-'+Date.now()+'@example.org';
 const reg=await page.request.post('/api/auth/register',{data:{name:'Pipeline tester',email,password:'Valid-pipeline-password'}});
 expect(reg.ok()).toBeTruthy();

 const healthRes=await page.request.get('/api/health');
 expect(healthRes.ok()).toBeTruthy();
 const health=await healthRes.json();
 expect(['enabled','disabled']).toContain(health.llm);

 await page.goto('/diagnosis/');
 await expect(page.getByTestId('llm-disabled-badge')).toContainText('LLM / AKM: Disabled');
 await expect(page.getByRole('heading',{name:'End-to-end plant health diagnosis'})).toBeVisible();

 // Check WCAG 2.1 AA on /diagnosis/ before running
 const axeBefore=await new AxeBuilder({page}).withTags(['wcag2a','wcag2aa','wcag21aa']).analyze();
 expect(axeBefore.violations.map(v=>v.id)).toEqual([]);

 // Upload specimen + enter partial env (leaving others blank)
 await page.getByLabel('Leaf specimen image (PNG, JPEG, WEBP)').setInputFiles('public/apple.jpg');
 await page.getByLabel('Temperature (°C)').fill('24.5');
 await page.getByLabel('Humidity (%)').fill('78');

 await page.getByRole('button',{name:'Run non-LLM diagnosis'}).click();

 const cvddmReady=health.inference==='enabled'&&(health.modules?.cvddm?.available!==false);
 if(cvddmReady){
  // Real PyTorch CVDDM + MCCE + Treatment + DPSM E2E assertions
  await expect(page.getByRole('region',{name:'Vision classification and severity'})).toBeVisible({timeout:30000});
  await expect(page.getByText('LLM used: false')).toBeVisible();
  await expect(page.getByRole('region',{name:'Vision classification and severity'}).getByText('AKM: unavailable')).toBeVisible();
  await expect(page.getByRole('region',{name:'MCCE probable causes'})).toBeVisible();
  await expect(page.getByRole('region',{name:'Treatment, prevention and citations'})).toBeVisible();
  await expect(page.getByText('Zero-dosage-fabrication policy:')).toBeVisible();
  await expect(page.getByRole('region',{name:'DPSM scenario comparison'})).toBeVisible();
  const forecast=page.getByRole('region',{name:'DPSM scenario comparison'});
  if(await page.getByText('Unverified raw grade').count()){
   await expect(forecast.getByRole('heading',{name:'Forecast withheld'})).toBeVisible();
   await expect(forecast.locator('svg')).toHaveCount(0);
  }else await expect(forecast.locator('svg polyline').first()).toBeVisible();
  await expect(page.getByRole('region',{name:'Diagnosis history'}).locator('tbody tr').first()).toBeVisible();

  const axeAfter=await new AxeBuilder({page}).withTags(['wcag2a','wcag2aa','wcag21aa']).analyze();
  expect(axeAfter.violations.map(v=>v.id)).toEqual([]);
 }else{
  // CPU-only runtime without torch: verify graceful 503 error notice
  await expect(page.getByRole('status')).toContainText(/PyTorch|unavailable/i);
 }

 // Verify LLM/AKM status messaging on /assistant/ and /models/
 await page.goto('/assistant/');
 if(health.llm==='enabled'){
  await expect(page.getByText(/AKM:/)).toBeVisible();
 }else{
  await expect(page.getByText('LLM / Generative AI: Disabled')).toBeVisible();
 }

 await page.goto('/models/');
 await page.getByRole('button',{name:'AKM',exact:true}).click();
 if(health.llm==='enabled'){
  await expect(page.getByText(/AKM enabled using local quantized GGUF/i)).toBeVisible();
 }else{
  await expect(page.getByText(/currently disabled/i)).toBeVisible();
 }
 expect(faults).toEqual([]);
});
