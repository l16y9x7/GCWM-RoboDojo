// Offline render regression: execute the real console code with only DOM output sinks.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const nodes = new Map();
function element(selector) {
  if (!nodes.has(selector)) nodes.set(selector, {innerHTML: '', textContent: '', value: ''});
  return nodes.get(selector);
}
const context = vm.createContext({
  console,
  document: {
    addEventListener() {},
    querySelector: element,
    querySelectorAll: () => [],
    getElementById: id => element(`#${id}`),
  },
  window: {addEventListener() {}},
  fetch: () => { throw new Error('Render checks must not call the network'); },
});
const web = path.resolve(__dirname, '../web');
vm.runInContext(fs.readFileSync(path.join(web, 'episodes.js'), 'utf8'), context);
const app = fs.readFileSync(path.join(web, 'app.js'), 'utf8');
const bootstrap = app.lastIndexOf('\nrenderShell();');
assert.ok(bootstrap > 0, 'console bootstrap boundary exists');
vm.runInContext(app.slice(0, bootstrap), context);

function render(itemStates, batchState, runStatus = 'stopped') {
  context.batchFixture = {
    batch_id: 'batch-status', name: 'slim_test', policy_id: 'policy-test', state: batchState,
    items: itemStates.map((value, index) => ({
      item_id: `item-${index}`, task_name: 'stack_bowls_random', seed: 0,
      ...(typeof value === 'string' ? {state: value} : value),
    })),
  };
  context.runStatusFixture = runStatus;
  vm.runInContext(`
    state.batches = [batchFixture];
    state.selectedBatchId = batchFixture.batch_id;
    state.batchDataFresh = true;
    state.batchStatuses = {[batchFixture.batch_id]: {status: runStatusFixture}};
    renderBatches();
  `, context);
  const rows = element('[data-slot="current-items"]').innerHTML;
  const status = rows.match(/data-label="状态"><span class="status-text ([^"]+)">([^<]+)<\/span>/);
  assert.ok(status, rows);
  return {
    style: status[1], text: status[2],
    actions: element('[data-slot="current-batch-actions"]').innerHTML,
    selector: element('[data-slot="current-batch-selector"]').innerHTML,
  };
}

let checks = 0;
function expect(itemStates, batchState, expectedText, expectedStyle, runStatus = 'stopped') {
  const result = render(itemStates, batchState, runStatus);
  assert.equal(result.text, expectedText, JSON.stringify({itemStates, batchState}));
  assert.equal(result.style, expectedStyle);
  checks++;
  return result;
}

const stopped = expect(['stopped'], 'stopped', '已停止', 'paused');
assert.match(stopped.selector, /slim_test · 已停止/);
assert.match(stopped.actions, /恢复 \/ 重跑/);
assert.doesNotMatch(stopped.actions, /data-batch-action="stop"/);

// The item is already stopped while its assignment is still being cleaned up.
const cleaning = expect(['stopped'], 'running', '已停止', 'paused', 'running');
assert.match(cleaning.actions, /data-batch-action="stop"/);
assert.doesNotMatch(cleaning.actions, /恢复 \/ 重跑/);
const interrupted = expect(['interrupted'], 'paused', '异常', 'error');
assert.match(interrupted.actions, /恢复 \/ 重跑/);
expect(['succeeded', 'stopped'], 'stopped', '已停止', 'paused');
expect(['paused'], 'paused', '已停止', 'paused');
expect(['cancelled'], 'cancelled', '已停止', 'paused');
expect(['queued'], 'paused', '已停止', 'paused');
expect(['queued'], 'stopped', '已停止', 'paused');
expect(['queued'], 'stopping', '停止中', 'running', 'stopping');
expect(['queued', 'stopped'], 'queued', '待分配', 'queued', 'running');
expect(['queued', 'succeeded'], 'queued', '待分配', 'queued', 'running');
expect(['preparing', 'stopped'], 'running', '环境准备中', 'running', 'running');
expect(['scene_ready', 'stopped'], 'running', '环境准备中', 'running', 'running');
expect(['assigned', 'queued'], 'running', '已分配', 'assigned', 'running');
expect(['running', 'preparing'], 'running', '策略服务运行中', 'running', 'running');
expect(['running', 'exception'], 'running', '策略服务运行中', 'running', 'running');
expect(['running'], 'stopping', '停止中', 'running', 'stopping');
expect(['exception', 'stopped'], 'stopped', '异常', 'error');
expect(['failed', 'queued'], 'queued', '失败', 'failed', 'running');
expect([{state: 'failed', result: {success: false, source: 'robodojo_runtime'}}], 'completed', '异常', 'error', 'completed');
expect(['succeeded', 'succeeded'], 'completed', '已完成', 'completed', 'completed');
expect(['unrecognized'], 'queued', '未知', 'queued', 'running');
vm.runInContext(`
  state.batchMetrics['batch-status'] = {items: {'item-0': {
    simulation_run_id: 'sim1', sim_step: 217, step_limit: 300, step_limit_source: 'task',
    python_calls: 100, python_call_limit: 100, python_budget_exhausted: true,
  }}};
`, context);
render([{state: 'failed', simulation_run_id: 'sim1'}], 'completed');
assert.match(element('[data-slot="selected-batch"]').innerHTML, /217 \/ 300（上限取自任务配置）/);
assert.match(element('[data-slot="current-items"]').innerHTML, /217 \/ 300/);
assert.match(element('[data-slot="selected-batch"]').innerHTML, /Python 调用 100 \/ 100（已耗尽）/);
render([{state: 'running', simulation_run_id: 'sim2'}], 'running');
assert.doesNotMatch(element('[data-slot="selected-batch"]').innerHTML, /217 \/ 300/);
assert.equal(vm.runInContext("stepUsageText({sim_step: 0, sim_step_source: 'frame'})", context), '0 / —（最后记录帧）');
const code = {
  revision: 'a'.repeat(64), git_source_commit: 'b'.repeat(40), git_commit: 'c'.repeat(40),
  git_dirty: true, dependencies: ['Shared'],
};
render([{state: 'running', policy_code: code, attempts: [
  {attempt_number: 1, policy_code: {revision: 'd'.repeat(64)}},
  {attempt_number: 2, policy_code: code},
]}], 'running');
const versions = element('[data-slot="selected-batch"]').innerHTML;
assert.match(versions, /第 1 次 d{10}</);
assert.match(versions, /第 2 次 b{7} · a{10} \*</);
assert.match(versions, /启动时 HEAD c{40}/);
assert.match(versions, /共享依赖 Shared/);
context.resultFixture = {identity: {batch_id: 'batch-status'}, result_id: 'sim1', policy_code: code};
context.document.createElement = () => ({});
context.mountCommandSnapshots = () => {};
context.episodeInfo = {};
vm.runInContext(`
  state.results = [resultFixture];
  renderResults();
  updateEpisodeReplay = () => {};
  const episodeMain = {prepend() {}, querySelectorAll() {return [];}};
  renderEpisodeDetail(resultFixture, null, episodeMain, episodeInfo);
`, context);
assert.match(element('[data-slot="results"]').innerHTML, /版本 b{7} · a{10}/);
assert.match(context.episodeInfo.innerHTML, /SHA-256 a{64}/);
vm.runInContext("renderEpisodeDetail({result_id: 'sim1'}, null, episodeMain, episodeInfo)", context);
assert.match(context.episodeInfo.innerHTML, /策略版本<\/span><strong>未记录</);
assert.doesNotMatch(context.episodeInfo.innerHTML, /SHA-256/);
console.log(`${checks} batch task status render checks passed.`);
