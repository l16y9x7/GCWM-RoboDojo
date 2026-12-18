// Read-only smoke test. Every mutation is intercepted inside Playwright, including
// the form submissions below. With no CONSOLE_URL it never makes a network request.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {execFileSync} = require('node:child_process');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const suite = 'custom_beyond/1.0.0';
const origin = new URL(process.env.CONSOLE_URL || 'http://console-test.invalid').origin;
const live = Boolean(process.env.CONSOLE_URL);
const root = path.resolve(__dirname, '../..');

function fixtures() {
  const json = execFileSync(process.env.PYTHON || 'python', ['-B', '-c',
    'import json; from core.benchmark_registry import benchmarks; print(json.dumps([{**b.identity,"name":b.name,"ready_task_count":len(b.tasks),"groups":b.groups(),"layouts":b.layouts(),"task_specs":list(b.tasks.values())} for b in benchmarks()]))'],
    {cwd:root,env:{...process.env,PYTHONPATH:path.join(root,'console')}});
  const benchmarks = JSON.parse(json);
  const x5 = benchmarks.find(b => b.benchmark_id === 'custom_beyond');
  const cap = {benchmark_id:x5.benchmark_id,benchmark_version:x5.benchmark_version,task_ids:x5.task_specs.map(t=>t.task_id)};
  const workstations = [{workstation_id:'test-only-1',state:'idle',benchmark_capabilities:[cap]}];
  return url => {
    if (url.pathname === '/api/tasks') return benchmarks.find(b=>b.benchmark_id===url.searchParams.get('benchmark_id'));
    return {
      '/api/benchmarks': {benchmarks},
      '/api/nodes': {nodes:[{node_id:'test-only',state:'online',metadata:{runtime:{workstations}},workstations}]},
      '/api/workstation-pool': {configured:1,registered:1,occupied:0},
      '/api/policies':{policies:[]}, '/api/policy-resources':{resources:[]},
      '/api/batches':{batches:[]}, '/api/health':{status:'ok'},
    }[url.pathname] || {};
  };
}

(async () => {
  const mock = live ? null : fixtures();
  const browser = await chromium.launch({
    headless:true, ...(process.env.CHROMIUM_EXECUTABLE ? {executablePath:process.env.CHROMIUM_EXECUTABLE} : {}),
    args:['--disable-background-networking','--disable-sync','--no-first-run']
  });
  const page = await browser.newPage({viewport:{width:1580,height:1150},locale:'zh-CN',
    timezoneId:'Asia/Shanghai',serviceWorkers:'block'});
  const errors=[], posts=[];
  page.setDefaultTimeout(15000);
  page.on('pageerror',e=>errors.push(e.message));
  await page.route('**/*', async route => {
    const req=route.request(), url=new URL(req.url());
    if (url.origin!==origin) return route.abort();
    if (req.method()!=='GET') {
      if (req.method()==='POST' && url.pathname==='/api/batches') {
        posts.push(req.postDataJSON());
        return route.fulfill({status:400,json:{error:{message:'浏览器测试已在本地拦截'}}});
      }
      errors.push('Blocked unexpected request '+req.method()+' '+url.pathname);
      return route.abort();
    }
    if (live) return route.continue();
    if (url.pathname.startsWith('/api/')) return route.fulfill({json:mock(url)});
    const name=url.pathname==='/'?'index.html':url.pathname.slice(1);
    if (['index.html','app.js','episodes.js','command_snapshots.js','vendor/github-dark.min.css'].includes(name)) {
      return route.fulfill({path:path.join(root,'console/web',name)});
    }
    return route.fulfill({status:404,body:''});
  });
  try {
    const form=page.locator('#batch-form');
    const panel=page.locator('.suite-guide');
    const choose=page.locator('#benchmark-select');
    const scope=page.locator('#task-scope');
    const selected=page.locator('#batch-form [name="task_name"]');
    const hint=page.locator('[data-slot="task-plan-hint"]');
    await page.goto(origin+'/#view=batches&benchmark='+suite);
    await panel.waitFor();
    assert.equal(await choose.inputValue(),suite);
    assert.equal(await selected.locator('option').count(),10);
    await page.locator('[data-slot="suite-ready"]').filter({hasText:/\d+ 个兼容工位/}).waitFor();
    const support=await panel.locator('[data-slot="suite-ready"]').innerText();
    await panel.locator('summary').click();
    assert.equal(await panel.locator('.suite-task').count(),10);
    await scope.selectOption('development');
    assert.match(await hint.innerText(),/26 次/);
    if (process.env.UI_REVIEW_DIR) {
      fs.mkdirSync(process.env.UI_REVIEW_DIR,{recursive:true});
      await page.locator('section.section').filter({has:form}).screenshot({
        path:path.join(process.env.UI_REVIEW_DIR,live?'console-33.png':'offline-form.png'),animations:'disabled'});
    }
    await panel.locator('summary').click();
    await scope.selectOption('selected');
    await selected.selectOption('late_signal');
    await form.locator('[name="layout_ids"]').fill('0,1');
    await form.locator('[name="layout_ids"]').blur();
    assert.match(await form.locator('.layout-summary').innerText(),/相邻偶数.*留出 4、5/);
    await form.locator('#batch-name').fill('X5 · browser-only check');
    for (const [value,count] of [['selected',2],['development',26],['paired',12],['transfer',13],['all-layouts',39]]) {
      await scope.selectOption(value);
      const sent=page.waitForResponse(r=>r.request().method()==='POST' && new URL(r.url()).pathname==='/api/batches');
      await form.locator('[type="submit"]').click();
      assert.equal((await sent).status(),400);
      const payload=posts.at(-1);
      assert.equal(payload.benchmark_id+'/'+payload.benchmark_version,suite);
      assert.equal(payload.task_plan.length,count);
      assert.ok(payload.task_plan.every(row=>row.seed===0 && row.repeat_count===1));
      assert.ok(!('preset' in payload));
      if (value==='selected') assert.deepEqual(payload.task_plan.map(row=>row.layout_id),[0,1]);
    }
    await choose.selectOption('custom10/0.1.0');
    await page.waitForFunction(()=>state.taskCatalogLoaded && state.taskSpecs.length===10);
    assert.equal(await panel.isVisible(),false);
    assert.ok(await scope.locator('[value="development"]').isDisabled());
    await choose.selectOption(suite);
    await panel.waitFor();
    await page.reload();
    await panel.waitFor();
    assert.equal(await choose.inputValue(),suite);
    await page.setViewportSize({width:390,height:844});
    await panel.locator('summary').click();
    assert.ok(await panel.evaluate(el=>el.scrollWidth<=el.clientWidth+2));
    assert.equal(posts.length,5);
    assert.deepEqual(errors,[]);
    console.log(JSON.stringify({live,support,tasks:10,intercepted:posts.map(p=>p.task_plan.length),
      writesForwarded:0,reload:true,mobile:true,errors}));
  } catch (e) {
    console.error(errors, await formState(page));
    throw e;
  } finally { await browser.close(); }
})().catch(e=>{ console.error(e); process.exitCode=1; });

async function formState(page) {
  return page.evaluate(()=>({
    selected:document.querySelector('#benchmark-select')?.value,
    scope:document.querySelector('#task-scope')?.value,
    hint:document.querySelector('[data-slot="task-plan-hint"]')?.textContent,
    status:document.querySelector('[data-slot="suite-ready"]')?.textContent,
    formErrors:[...document.querySelectorAll('#batch-form :invalid')].map(el=>el.id || el.name)
  })).catch(()=>({}));
}
