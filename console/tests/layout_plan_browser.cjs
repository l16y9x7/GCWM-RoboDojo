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
      const payload = route.request().postDataJSON();
      submitted.push(payload.task_plan ?? payload);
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

    await page.locator('#task-scope').selectOption('non-open-sample');
    const hint = page.locator('[data-slot="task-plan-hint"]');
    const random = page.locator('#include-random');
    assert.equal(await row.isVisible(), false);
    assert.equal(await random.isChecked(), false);
    assert.match(await hint.innerText(), /Seed 1 .*共 34 次/);
    const once = await submit();
    assert.equal(once.length, 34);
    assert.equal(new Set(once.map(item => item.task_name)).size, 34);
    assert.ok(once.every(item => item.seed === 1 && item.repeat_count === 1 && !item.task_name.endsWith('_random')));
    await random.check();
    await page.locator('#evaluation-seed').selectOption('2');
    assert.match(await hint.innerText(), /Seed 2 .*共 46 次/);
    const variants = await submit();
    const expectedOnce = await page.evaluate(() => Object.entries(state.taskGroups)
      .filter(([group]) => group !== 'open').flatMap(([, tasks]) => tasks)
      .map(task_name => ({task_name, seed: 2, layout_id: Math.min(...state.layoutCatalog[task_name][2]), repeat_count: 1})));
    const byName = (a, b) => a.task_name.localeCompare(b.task_name);
    assert.deepEqual(variants.slice().sort(byName), expectedOnce.sort(byName));
    const sampleCount = page.locator('#sample-count');
    await sampleCount.fill('2');
    assert.match(await hint.innerText(), /共 92 次/);
    const twoWithVariants = await submit();
    assert.equal(twoWithVariants.length, 92);
    await random.uncheck();
    assert.match(await hint.innerText(), /共 68 次/);
    const two = await submit();
    assert.equal(two.length, 68);
    assert.ok(two.every(item => item.seed === 2 && item.repeat_count === 1 && !item.task_name.endsWith('_random')));
    const expectedTwo = await page.evaluate(() => Object.entries(state.taskGroups)
      .filter(([group]) => group !== 'open').flatMap(([, tasks]) => tasks)
      .flatMap(task_name => [...state.layoutCatalog[task_name][2]].sort((a,b) => a-b).slice(0, 2)
        .map(layout_id => ({task_name, seed: 2, layout_id, repeat_count: 1}))));
    assert.deepEqual(twoWithVariants.slice().sort(byName), expectedTwo.slice().sort(byName));
    assert.deepEqual(two.slice().sort(byName), expectedTwo.filter(item => !item.task_name.endsWith('_random')).sort(byName));
    await sampleCount.fill('0');
    await page.locator('#evaluation-seed').selectOption('1');
    await page.locator('#task-scope').selectOption('non-open');
    assert.equal(await sampleCount.isDisabled(), true);
    assert.equal(await random.isVisible(), false);
    const fullBatch = await submit();
    assert.equal(fullBatch.preset, 'agent_full');
    assert.equal(fullBatch.seed, 1);
    const benchmarkPlan = await page.evaluate(() => buildNonOpenLayoutPlan(1));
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
    await page.locator('[data-action="add-task"]').click();
    const secondRow = page.locator('#batch-form .task-item').nth(1);
    await secondRow.locator('select').selectOption('hang_mugs');
    await secondRow.locator('[name=layout_count]').fill('2');
    const multiTaskPlan = await submit();
    assert.equal(multiTaskPlan.length, 7);
    assert.deepEqual([...new Set(multiTaskPlan.map(item => item.task_name))], ['stack_blocks', 'hang_mugs']);
    assert.equal(multiTaskPlan.filter(item => item.task_name === 'hang_mugs').length, 2);
    await secondRow.locator('[data-action="remove-task"]').click();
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
    assert.equal(submitted.length, 8);
    await count.fill('5');
    const sparse = await page.evaluate(() => buildLayoutPlan({
      task: 'stack_blocks', seeds: [2], catalog: {2: [8, 3]}, text: '', count: 2
    }).map(x => x.layout_id));
    assert.deepEqual(sparse, [3, 8]);
    assert.deepEqual(await page.evaluate(() => [
      stateText(itemVerdict({state: 'succeeded'})),
      stateText(itemVerdict({state: 'failed', result: {success: false, source: 'robodojo_result'}})),
      stateText(itemVerdict({state: 'failed', result: {success: false, source: 'robodojo_runtime'}})),
      stateText(itemVerdict({state: 'failed', result: {success: false, source: 'robodojo_result', error: {code: 'simulation_lifecycle_incomplete'}}})),
      stateText(itemVerdict({state: 'exception'})),
      stateText(itemVerdict({state: 'scene_ready'})),
      stateClass('exception'),
      completedCount({items: [{state: 'succeeded'}, {state: 'failed'}, {state: 'exception'}, {state: 'running'}]}),
      canRetryItem({state: 'exception', attempt_number: 1}, {state: 'completed'}),
      canRetryItem({state: 'failed', attempt_number: 4}, {state: 'completed'}),
      canRetryItem({state: 'exception', attempt_number: 1}, {state: 'paused'}),
    ]), ['成功', '失败', '异常', '异常', '异常', '环境准备中', 'error', 3, true, false, false]);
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
