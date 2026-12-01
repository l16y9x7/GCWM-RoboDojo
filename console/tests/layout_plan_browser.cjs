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
    async function submit() {
      const response = page.waitForResponse(r => r.url().endsWith('/api/batches') && r.request().method() === 'POST');
      await page.getByRole('button', {name: '创建批次', exact: true}).click();
      await response;
      return submitted.at(-1);
    }
    await page.goto((process.env.CONSOLE_URL || 'http://127.0.0.1:29541') + '/#view=batches');
    const row = page.locator('#batch-form .task-item').first();
    const count = row.locator('[name=layout_count]');
    const layouts = row.locator('[name=layout_ids]');
    const summary = row.locator('.layout-summary');
    await row.locator('select').selectOption('stack_blocks');
    await page.locator('#evaluation-seed').selectOption('1');
    await summary.getByText(/Seed 1 可用 55 个/).waitFor();
    await page.locator('#batch-name').fill('layout plan check');

    await page.locator('#task-scope').selectOption('non-open');
    const benchmarkPlan = await submit();
    assert.equal(benchmarkPlan.length, 1700);
    assert.ok(benchmarkPlan.every(item => item.seed === 1));
    const benchmarkCounts = Object.fromEntries(
      [...new Set(benchmarkPlan.map(item => item.task_name))].map(task => [
        task, benchmarkPlan.filter(item => item.task_name === task).length
      ])
    );
    assert.equal(Object.keys(benchmarkCounts).length, 46);
    assert.equal(benchmarkCounts.stack_blocks, 25);
    assert.equal(benchmarkCounts.stack_blocks_random, 25);
    assert.equal(benchmarkCounts.cover_blocks, 50);

    await page.locator('#task-scope').selectOption('selected');
    await page.locator('#evaluation-seed').selectOption('2');
    await count.fill('5');
    assert.match(await summary.innerText(), /共 5 次/);
    const expected = (seed, ids) => ids.map(layout_id => ({
      task_name: 'stack_blocks', seed, layout_id, repeat_count: 1
    }));
    assert.deepEqual(await submit(), expected(2, [0, 1, 2, 3, 4]));
    await layouts.fill('0,2,4');
    assert.equal(await count.isDisabled(), true);
    assert.equal(await count.inputValue(), '3');
    assert.deepEqual(await submit(), expected(2, [0, 2, 4]));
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
      task: 'stack_blocks', seeds: [2], catalog: {2: [8, 3]}, text: '', count: 2
    }).map(x => x.layout_id));
    assert.deepEqual(sparse, [3, 8]);
    for (const width of [1920, 1440, 960]) {
      await page.setViewportSize({width, height: 900});
      const gaps = await row.evaluate(el => {
        const boxes = [...el.querySelectorAll('select,input')].map(e => e.getBoundingClientRect());
        return boxes.slice(1).map((box, i) => box.left - boxes[i].right);
      });
      assert.ok(gaps.every(gap => gap >= 9.9 && Math.abs(gap - gaps[0]) < 0.1), JSON.stringify(gaps));
      console.log('viewport', width, 'field gaps', gaps);
    }
    console.log('Single-seed selection, 34-task layout expansion, explicit layouts and sparse IDs passed.');
  } finally {
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
