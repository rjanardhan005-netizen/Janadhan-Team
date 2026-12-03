import {test,expect} from '@playwright/test';
import AxeBuilder from '@axe-core/playwright';
import {names} from '../app/views';
test('Desktop routes, secure registration, field entry, retrieval, theme and accessibility',async({page})=>{
 await page.goto('/register/');await page.getByLabel('Display name').fill('Validation researcher');await page.getByLabel('Email').fill('browser-'+Date.now()+'@example.org');await page.getByLabel('Password',{exact:true}).fill('Browser-workspace-strong');await page.getByRole('button',{name:'Create account'}).click();await page.getByRole('link',{name:'Continue'}).click();
 await expect(page.getByRole('heading',{name:'Field overview.'})).toBeVisible();
 const faults:string[]=[];page.on('pageerror',e=>faults.push(e.message));
 await page.goto('/farms/');await page.getByRole('button',{name:'Add record'}).click();await page.getByLabel('Record name').fill('Browser orchard');await page.getByRole('button',{name:'Save record'}).click();await expect(page.getByRole('cell',{name:'Browser orchard'})).toBeVisible();
 await page.goto('/assistant/');await page.getByLabel('Search the agricultural library').fill('apple');await page.getByRole('button',{name:'Search references'}).click();await expect(page.getByText('SOURCE MATCHES',{exact:true})).toBeVisible();
 for(const path of Object.keys(names).filter(v=>!['home','login','register','recover'].includes(v))){const resp=await page.goto('/'+path+'/');expect(resp?.status()).toBe(200);await expect(page.locator('main h1')).toBeVisible();expect(await page.getByText('Application error:',{exact:false}).count()).toBe(0)}
 expect(faults).toEqual([]);await page.goto('/dashboard/');await page.getByRole('button',{name:'Toggle color theme'}).click();await expect(page.locator('html')).toHaveAttribute('data-theme','dark');
 const results=await new AxeBuilder({page}).withTags(['wcag2a','wcag2aa','wcag21aa']).analyze();expect(results.violations.map(r=>r.id)).toEqual([]);
 await page.screenshot({path:'validation/dashboard.png',fullPage:true});
});
test('Phone layout and offline local navigation',async({page})=>{
 await page.setViewportSize({width:390,height:844});await page.route(/^https:\/\//,r=>r.abort());await page.goto('/');await expect(page.getByRole('heading',{name:'Fieldwork starts here.'})).toBeVisible();expect(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)).toBeTruthy();
 await page.getByRole('button',{name:'Open navigation'}).click();await page.getByRole('navigation').getByRole('link',{name:'Reference library',exact:false}).count();
 await page.getByRole('navigation').getByRole('link',{name:'Knowledge library'}).click();await expect(page.getByRole('heading',{name:'Open your workspace'})).toBeVisible();
 await page.goto('/');await page.screenshot({path:'validation/mobile.png',fullPage:true});
});
