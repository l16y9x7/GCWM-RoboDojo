// No browser, network, batches, or simulator: exercise the real frontend planners.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const {execFileSync} = require('node:child_process');
const root = path.resolve(__dirname, '../..');
const source = fs.readFileSync(path.join(root, 'console/web/app.js'), 'utf8');
const registry = JSON.parse(execFileSync(process.env.PYTHON || 'python', ['-c',
  'import json; from core.benchmark_registry import benchmarks; print(json.dumps([{**b.identity,"groups":b.groups(),"layouts":b.layouts(),"specs":list(b.tasks.values())} for b in benchmarks()]))'],
  {cwd: root, env: {...process.env, PYTHONPATH: path.join(root, 'console')}}));
const context = vm.createContext({state: {}});
for (const name of ['buildLayoutPlan', 'pairedLayoutCounts', 'buildNonOpenLayoutPlan', 'parseLayoutIds',
  'selectedBenchmark', 'benchmarkLabel', 'benchmarkTaskNames', 'taskScopeOptions',
  'buildBenchmarkLayoutPlan', 'buildScopeLayoutPlan', 'syncTaskPlanMode', 'submitBatch']) {
  const start = source.search(new RegExp(`(?:async )?function ${name}\\(`));
  assert.ok(start >= 0, name);
  const tail = source.slice(start);
  const end = tail.search(/\n(?:async )?function |\ndocument\.addEventListener/);
  vm.runInContext(end < 0 ? tail : tail.slice(0, end), context);
}
for (const benchmark of registry) {
  context.state.taskGroups = benchmark.groups;
  context.state.taskSpecs = benchmark.specs;
  context.state.layoutCatalog = benchmark.layouts;
  context.state.benchmarkId = benchmark.benchmark_id;
  context.state.benchmarkVersion = benchmark.benchmark_version;
  for (let seed = 0; seed < 3; seed++) {
    if (benchmark.benchmark_id === 'robodojo') {
      const plan = context.buildNonOpenLayoutPlan(seed);
      assert.equal(plan.length, 1700);
      assert.ok(plan.every(row => row.seed === seed && row.task_name !== 'arrange_tableware_relations'));
      assert.equal(context.buildScopeLayoutPlan('non-open', seed).length, 1700);
      for (const count of [1, 2, 3]) {
        for (const includeRandom of [false, true]) {
          const sample = context.buildScopeLayoutPlan('non-open-sample', seed, count, includeRandom);
          assert.equal(sample.length, 34 * count);
          assert.equal(sample.filter(row => row.task_name === 'stack_blocks').length,
            includeRandom ? Math.floor(count / 2) : count);
          assert.equal(sample.filter(row => row.task_name === 'stack_blocks_random').length,
            includeRandom ? Math.ceil(count / 2) : 0);
        }
      }
      assert.throws(() => context.buildScopeLayoutPlan('all-tasks', seed, 1), /不适用/);
      assert.throws(() => context.buildScopeLayoutPlan('all-layouts', seed), /不适用/);
    } else if (benchmark.benchmark_id === 'custom_beyond') {
      const plan = scope => context.buildScopeLayoutPlan(scope, seed);
      const key = row => [row.task_name, row.seed, row.layout_id].join(':');
      const all = plan('all-layouts'), dev = plan('development'), hold = plan('transfer'), pairs = plan('paired');
      assert.equal(all.length, 39);
      assert.equal(dev.length, 26);
      assert.equal(hold.length, 13);
      assert.equal(pairs.length, 12);
      assert.equal(new Set(dev.concat(hold).map(key)).size, 39);
      assert.ok(all.every(t => dev.concat(hold).some(v => key(v) === key(t))));
      assert.ok(pairs.every(t => dev.some(v => key(v) === key(t)) &&
        pairs.some(v => v.task_name === t.task_name && v.layout_id === (t.layout_id ^ 1))));
      assert.throws(() => plan('non-open'), /不适用/);
    } else {
      assert.throws(() => context.buildNonOpenLayoutPlan(seed), /34/);
      assert.throws(() => context.buildScopeLayoutPlan('non-open', seed), /不适用/);
      assert.throws(() => context.buildScopeLayoutPlan('non-open-sample', seed, 1), /不适用/);
      const task = 'arrange_tableware_relations';
      const selection = {task, seeds: [seed], catalog: benchmark.layouts[task], text: '', count: 5};
      assert.equal(context.buildLayoutPlan(selection).length, 5);
      assert.throws(() => context.buildLayoutPlan({...selection, text: '5'}), /没有布局/);
      for (const count of [1, 3]) {
        const sample = context.buildScopeLayoutPlan('all-tasks', seed, count);
        assert.equal(sample.length, 10 * count);
        assert.equal(new Set(sample.map(row => row.task_name)).size, 10);
        assert.ok(sample.every(row => row.seed === seed && row.repeat_count === 1));
      }
      assert.throws(() => context.buildScopeLayoutPlan('all-tasks', seed, 4), /只有 3 个布局/);
      for (const invalidCount of [null, NaN, 0, -1, 1.5]) {
        assert.throws(() => context.buildScopeLayoutPlan('all-tasks', seed, invalidCount), /正整数/);
      }
      const all = context.buildScopeLayoutPlan('all-layouts', seed);
      const expected = Object.values(benchmark.groups).flat().flatMap(task_name =>
        benchmark.layouts[task_name][seed].map(layout_id => ({task_name, seed, layout_id, repeat_count: 1})));
      assert.deepEqual(JSON.parse(JSON.stringify(all)), expected);
      assert.equal(all.length, 32);
      assert.equal(new Set(all.map(row => `${row.task_name}:${row.seed}:${row.layout_id}`)).size, all.length);
      assert.throws(() => context.buildScopeLayoutPlan('all-layouts', 3), /Seed/);
    }
  }
  assert.equal(context.benchmarkLabel(context.selectedBenchmark()), `${benchmark.benchmark_id} / ${benchmark.benchmark_version}`);
}
console.log('Benchmark planners: official 3 × 1700 and pairing unchanged; custom 10 tasks / 32 layouts per seed passed.');

// Names ending in _random are independent custom tasks, and grouped duplicates are not repeated.
context.state.benchmarkId = 'custom10';
context.state.taskGroups = {one: ['cup', 'cup_random'], two: ['cup']};
context.state.layoutCatalog = {cup: {0: [8, 3]}, cup_random: {0: [7]}, draft: {0: [0]}};
let customPlan = context.buildScopeLayoutPlan('all-tasks', 0, 1, true);
assert.deepEqual(JSON.parse(JSON.stringify(customPlan)), [
  {task_name: 'cup', seed: 0, layout_id: 3, repeat_count: 1},
  {task_name: 'cup_random', seed: 0, layout_id: 7, repeat_count: 1},
]);
assert.equal(context.buildScopeLayoutPlan('all-layouts', 0).length, 3);
delete context.state.layoutCatalog.cup_random;
assert.throws(() => context.buildScopeLayoutPlan('all-layouts', 0), /cup_random.*尚未加载/);

// Lightweight DOM: exercise the actual mode switch and submit handler with an in-memory POST stub.
function element(values = {}) {
  const classes = new Set();
  return {...values, classList: {
    toggle(name, enabled) { enabled ? classes.add(name) : classes.delete(name); },
    contains(name) { return classes.has(name); },
  }};
}
const scopeMarkup = source.match(/<select id="task-scope"[^>]*>(.*?)<\/select>/)[1];
const options = [...scopeMarkup.matchAll(/<option value="([^"]+)"[^>]*>(.*?)<\/option>/g)]
  .map(([, value, textContent]) => ({value, textContent}));
const elements = {
  '[name="task-scope"]': element({value: 'selected', options}),
  '#sample-options': element(), '#sample-count': element({value: '1'}),
  '#sample-count-label': element(), '#random-sample-options': element(),
  '#include-random': element({checked: true}),
  '[data-slot="task-rows"]': element(), '[data-action="add-task"]': element(),
  '[data-slot="task-plan-hint"]': element(), '#evaluation-seed': element({value: '1'}),
  '#batch-workstation-profile': element({value: ''}),
};
Object.defineProperty(elements['#sample-count'], 'valueAsNumber', {
  get() { return this.value === '' ? NaN : Number(this.value); },
  set(value) { this.value = String(value); },
});
const rowControl = element();
const form = {
  querySelector: selector => { assert.ok(elements[selector], selector); return elements[selector]; },
  querySelectorAll: selector => selector.endsWith(' select') ? [rowControl] : [],
  reportValidity: () => true,
};
context.document = {getElementById: id => ({
  'batch-form': form, 'batch-name': {value: 'in-memory verification'}, reserve: {value: '0'},
})[id]};
context.updateTaskLayouts = () => {};
const posted = [], notifications = [];
context.post = async (url, payload) => { posted.push({url, payload}); return {batch_id: 'mock'}; };
context.toast = (...args) => notifications.push(args);
context.refreshAll = async () => {};
context.showView = () => {};
function selectBenchmark(id) {
  const benchmark = registry.find(row => row.benchmark_id === id);
  assert.ok(benchmark, id);
  Object.assign(context.state, {benchmarkId: id, benchmarkVersion: benchmark.benchmark_version,
    taskGroups: benchmark.groups, taskSpecs: benchmark.specs, layoutCatalog: benchmark.layouts, taskCatalogLoaded: true});
  context.syncTaskPlanMode();
}
function selectScope(value) {
  elements['[name="task-scope"]'].value = value;
  context.syncTaskPlanMode();
}
const option = value => options.find(row => row.value === value);
const hint = elements['[data-slot="task-plan-hint"]'];
selectBenchmark('robodojo');
elements['#sample-count'].valueAsNumber = 50;
selectScope('non-open');
selectBenchmark('custom10');
assert.equal(elements['#sample-count'].valueAsNumber, 1);
assert.equal(elements['[name="task-scope"]'].value, 'selected');
for (const scope of ['non-open', 'non-open-sample']) {
  assert.equal(option(scope).hidden, true);
  assert.equal(option(scope).disabled, true);
}
for (const scope of ['all-tasks', 'all-layouts']) {
  assert.equal(option(scope).hidden, false);
  assert.equal(option(scope).disabled, false);
  assert.match(option(scope).textContent, /10 个任务/);
}
assert.equal(elements['#random-sample-options'].classList.contains('hidden'), true);
assert.equal(elements['#include-random'].disabled, true);
selectScope('all-tasks');
assert.equal(elements['[name="task-scope"]'].value, 'all-tasks');
assert.equal(elements['#sample-options'].classList.contains('hidden'), false);
assert.equal(elements['#sample-count'].disabled, false);
assert.equal(elements['#sample-count-label'].textContent, '每项布局数');
assert.equal(rowControl.disabled, true);
assert.match(hint.textContent, /10 个任务.*共 10 次/);
elements['#sample-count'].valueAsNumber = 4;
context.syncTaskPlanMode();
assert.match(hint.textContent, /只有 3 个布局/);
selectScope('all-layouts');
assert.equal(elements['#sample-count'].disabled, true);
assert.equal(elements['#sample-options'].classList.contains('hidden'), true);
assert.match(hint.textContent, /10 个任务.*全部已登记布局.*共 32 次/);
context.state.taskCatalogLoaded = false;
context.syncTaskPlanMode();
assert.match(hint.textContent, /正在加载/);
context.state.taskCatalogLoaded = true;
selectBenchmark('robodojo');
assert.equal(elements['#sample-count'].valueAsNumber, 50);
assert.equal(elements['[name="task-scope"]'].value, 'selected');
assert.equal(rowControl.disabled, false);
for (const scope of ['all-tasks', 'all-layouts']) assert.equal(option(scope).hidden, true);
assert.equal(option('non-open').disabled, false);
assert.equal(option('non-open').hidden, false);
assert.equal(elements['#random-sample-options'].classList.contains('hidden'), false);
elements['#sample-count'].valueAsNumber = 3;
selectScope('non-open-sample');
assert.equal(elements['#include-random'].disabled, false);
assert.equal(elements['#sample-count-label'].textContent, '每项总次数');
assert.match(hint.textContent, /标准 1 次、random 2 次.*共 102 次/);
console.log('Mode switching hides incompatible scopes, resets stale choices and restores official pairing controls.');
const episodes = fs.readFileSync(path.join(root, 'console/web/episodes.js'), 'utf8');
const budget = episodes.slice(episodes.indexOf('function withRunBudget(')).split('\nfunction pythonUsageText(')[0];
vm.runInContext(budget, context);
let usage = context.withRunBudget({}, {sim_step: 7, step_limit: 800, step_limit_source: 'manifest'});
assert.equal(usage.sim_step, 7);
assert.equal(usage.step_limit, 800);
assert.equal(usage.step_limit_source, 'manifest');
usage = context.withRunBudget({sim_step: 9, sim_step_source: 'runtime'}, {sim_step: 7});
assert.equal(usage.sim_step, 9);
console.log('Scheduler progress reaches UI without lowering an existing final counter.');

async function verifySubmission() {
  const button = {disabled: false};
  selectBenchmark('custom10');
  assert.equal(elements['#sample-count'].valueAsNumber, 4);
  elements['#sample-count'].valueAsNumber = 3;
  selectScope('all-tasks');
  await context.submitBatch(button);
  assert.equal(posted.length, 1);
  assert.equal(posted[0].url, '/batches');
  assert.equal(posted[0].payload.benchmark_id, 'custom10');
  assert.equal(posted[0].payload.benchmark_version, '0.1.0');
  assert.equal(posted[0].payload.task_plan.length, 30);
  assert.equal('preset' in posted[0].payload, false);
  assert.ok(posted[0].payload.task_plan.every(row => row.seed === 1 && row.repeat_count === 1));
  assert.equal(button.disabled, false);
  selectScope('all-layouts');
  await context.submitBatch(button);
  assert.equal(posted.length, 2);
  assert.equal(posted[1].payload.task_plan.length, 32);
  assert.equal('preset' in posted[1].payload, false);
  elements['[name="task-scope"]'].value = 'non-open';
  await context.submitBatch(button);
  assert.equal(posted.length, 2);
  assert.match(notifications.at(-1)[0], /不适用/);
  selectScope('all-tasks');
  elements['#sample-count'].valueAsNumber = 4;
  await context.submitBatch(button);
  assert.equal(posted.length, 2);
  assert.match(notifications.at(-1)[0], /只有 3 个布局/);
  selectBenchmark('robodojo');
  selectScope('non-open');
  await context.submitBatch(button);
  assert.equal(posted.length, 3);
  assert.equal(posted[2].payload.preset, 'agent_full');
  assert.equal(posted[2].payload.seed, 1);
  assert.equal('task_plan' in posted[2].payload, false);
  selectBenchmark('custom_beyond');
  assert.equal(option('development').hidden, false);
  for (const [scope, size] of [['development', 26], ['paired', 12], ['transfer', 13], ['all-layouts', 39]]) {
    selectScope(scope);
    assert.ok(hint.textContent.includes('共 ' + size + ' 次'));
    await context.submitBatch(button);
    const batch = posted.at(-1).payload;
    assert.equal(batch.benchmark_id, 'custom_beyond');
    assert.equal(batch.benchmark_version, '1.0.0');
    assert.equal(batch.task_plan.length, size);
    assert.equal('preset' in batch, false);
  }
  selectScope('paired');
  selectBenchmark('custom10');
  assert.equal(option('paired').hidden, true);
  assert.equal(elements['[name="task-scope"]'].value, 'selected');
  console.log('CustomBeyond passed: development, paired-only, transfer, full manifest; 3 x 39.');
  console.log('In-memory submissions: custom task_plan only; invalid counts/scopes blocked; official agent_full unchanged.');
}
verifySubmission().catch(error => { console.error(error); process.exitCode = 1; });
