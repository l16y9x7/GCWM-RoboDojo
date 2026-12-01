const assert = require('node:assert/strict');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');

async function main() {
  const browser = await chromium.launch({headless: true, executablePath: process.env.CHROMIUM_EXECUTABLE});
  try {
    const page = await browser.newPage({viewport: {width: 1440, height: 960}});
    const submitted = [];
    // Inspect exactly what the form submits without creating a batch in the target console.
    await page.route('**/api/batches', async route => {
      if (route.request().method() === 'GET') return route.continue();
      assert.equal(route.request().method(), 'POST');
      submitted.push(route.request().postDataJSON().task_plan);
      await route.fulfill({status: 400, json: {error: {message: 'test intercepted submission'}}});
    });
    await page.goto((process.env.CONSOLE_URL || 'http://127.0.0.1:29541') + '/#view=batches');
    const row = page.locator('#batch-form .task-item').first();
    const count = row.locator('[name=layout_count]');
    const layouts = row.locator('[name=layout_ids]');
    const summary = row.locator('.layout-summary');
    await row.locator('select').selectOption('stack_blocks');
    await summary.getByText(/Seed 2 可用 55 个/).waitFor();
    await page.locator('#batch-name').fill('layout plan check');
    await count.fill('5');
    assert.match(await summary.innerText(), /共 15 次/);
    async function submit() {
      const response = page.waitForResponse(r => r.url().endsWith('/api/batches') && r.request().method() === 'POST');
      await page.getByRole('button', {name: '创建批次', exact: true}).click();
      await response;
      return submitted.at(-1);
    }
    const expected = (seeds, ids) => seeds.flatMap(seed => ids.map(layout_id => ({
      task_name: 'stack_blocks', seed, layout_id, repeat_count: 1
    })));
    assert.deepEqual(await submit(), expected([0, 1, 2], [0, 1, 2, 3, 4]));
    await page.locator('#seed-mode').selectOption('manual');
    await row.locator('[name=seed]').fill('2');
    assert.deepEqual(await submit(), expected([2], [0, 1, 2, 3, 4]));
    await layouts.fill('0,2,4');
    assert.equal(await count.isDisabled(), true);
    assert.equal(await count.inputValue(), '3');
    assert.deepEqual(await submit(), expected([2], [0, 2, 4]));
    await layouts.fill('55');
    assert.match(await summary.innerText(), /Seed 2 没有布局 55/);
    await layouts.fill('');
    assert.equal(await count.inputValue(), '5');
    await count.fill('56');
    assert.match(await summary.innerText(), /Seed 2 只有 55 个布局/);
    await page.getByRole('button', {name: '创建批次', exact: true}).click();
    assert.equal(submitted.length, 3);
    await count.fill('5');
    const sparse = await page.evaluate(() => buildLayoutPlan({
      task: 'stack_blocks', seeds: [0, 2], catalog: {0: [1, 4, 9], 2: [3, 8]}, text: '', count: 2
    }).map(x => x.layout_id));
    assert.deepEqual(sparse, [1, 4, 3, 8]);
    for (const width of [1920, 1440, 960]) {
      await page.setViewportSize({width, height: 900});
      const gaps = await row.evaluate(el => {
        const boxes = [...el.querySelectorAll('select,input')].map(e => e.getBoundingClientRect());
        return boxes.slice(1).map((box, i) => box.left - boxes[i].right);
      });
      assert.ok(gaps.every(gap => gap >= 9.9 && Math.abs(gap - gaps[0]) < 0.1), JSON.stringify(gaps));
      console.log('viewport', width, 'field gaps', gaps);
    }
    console.log('Auto and manual seeds, explicit layouts, count validation and sparse IDs passed.');
  } finally {
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
