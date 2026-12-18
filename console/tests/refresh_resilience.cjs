// Real refresh functions with controlled responses; no server or task mutations.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const source = fs.readFileSync(path.join(__dirname, '../web/app.js'), 'utf8');

function load(context, name) {
  const start = source.search(new RegExp(`(?:async )?function ${name}\\(`));
  assert.ok(start >= 0, name);
  const tail = source.slice(start);
  const end = tail.search(/\n(?:async )?function /);
  vm.runInContext(end < 0 ? tail : tail.slice(0, end), context);
}

async function main() {
  const pending = new Map();
  const renders = [];
  const messages = [];
  const state = {
    busy: false, nodes: [], workstationPool: {}, batches: [], selectedBatchId: null,
    optimisticDeletedBatches: new Set(), refreshAt: {}, resultsAt: Date.now(),
    batchStatuses: {}, batchMetrics: {},
  };
  const context = vm.createContext({
    state, savingPoolSize: false, refreshAfterCurrent: false,
    document: {querySelector: selector => selector === '.view.active' ? {id: 'view-overview'} : null},
    captureRefreshScroll: () => ({}), restoreRefreshScroll: () => {},
    refreshDue: () => true, latestFirst: () => 0, toast: text => messages.push(text),
    renderMetrics: () => {}, renderProcesses: () => renders.push(['nodes', state.nodes.length]),
    renderBatches: () => renders.push(['batches', state.batches.length]),
    refreshQuery: url => new Promise((resolve, reject) => pending.set(url, {resolve, reject})),
  });
  load(context, 'refreshAll');
  const refresh = context.refreshAll();
  pending.get('/nodes').resolve({nodes: [{node_id: 'sim-node-63'}]});
  pending.get('/workstation-pool').resolve({slots: [{state: 'idle'}]});
  pending.get('/batches?limit=500&summary=1').resolve({batches: [{batch_id: 'batch-ten', state: 'running'}]});
  await new Promise(setImmediate);
  // Policy listing and every batch detail endpoint are still held open here.
  assert.deepEqual(renders, [['nodes', 1], ['batches', 1]]);
  assert.equal(state.workstationPool.slots[0].state, 'idle');
  assert.equal(state.selectedBatchId, 'batch-ten');
  assert.equal(state.busy, true);
  const requestCount = pending.size;
  await context.refreshAll(false, true);
  assert.equal(pending.size, requestCount, 'refresh must not pile up parallel requests');

  pending.get('/policies').reject(new Error('policy listing unavailable'));
  pending.get('/policy-resources').resolve({available: true, gpus: []});
  pending.get('/health').resolve({status: 'degraded'});
  pending.get('/batches/batch-ten?summary=1').resolve({batch_id: 'batch-ten', state: 'running'});
  pending.get('/batches/batch-ten/status').resolve({is_running: true});
  pending.get('/batches/batch-ten/metrics').resolve({steps: 1});
  await refresh;
  assert.equal(state.busy, false);
  assert.equal(state.nodes[0].node_id, 'sim-node-63');
  assert.equal(state.batchStatuses['batch-ten'].is_running, true);
  assert.ok(messages.some(message => message.includes('policy listing unavailable')));
  assert.ok(![...pending.keys()].some(url => url.startsWith('/results')));

  pending.clear();
  context.location = {hash: '#view=episodes&live=sim_test'};
  context.URLSearchParams = URLSearchParams;
  context.liveEpisode = {run: 'sim_test'};
  context.document.querySelector = selector => selector === '.view.active' ? {id: 'view-episodes'} : null;
  context.renderEpisodePage = () => {};
  await context.refreshAll(false, true);
  assert.equal(pending.size, 0, 'dashboard polling must stop during video playback');
  context.liveEpisode.finished = true;
  const enter = context.refreshAll(false, true);
  assert.deepEqual([...pending.keys()].sort(), ['/batches?limit=500&summary=1', '/health']);
  pending.get('/batches?limit=500&summary=1').resolve({batches: []});
  pending.get('/health').resolve({status: 'ok'});
  await enter;

  let timerCallback;
  let cleared = false;
  let requestSignal;
  let fetchOptions;
  const deadline = vm.createContext({
    AbortController,
    setTimeout: (callback, milliseconds) => {
      assert.equal(milliseconds, 12000);
      timerCallback = callback;
      return 1;
    },
    clearTimeout: id => {assert.equal(id, 1); cleared = true;},
    api: (_url, {signal}) => new Promise((_resolve, reject) => {
      requestSignal = signal;
      signal.addEventListener('abort', () => reject(new Error('aborted')), {once: true});
    }),
    fetch: async (_url, options) => {
      fetchOptions = options;
      return {status: 200, ok: true, json: async () => ({ok: true})};
    },
  });
  load(deadline, 'refreshQuery');
  const query = deadline.refreshQuery('/nodes');
  timerCallback();
  await assert.rejects(query, /状态查询超时/);
  assert.equal(requestSignal.aborted, true);
  assert.equal(cleared, true);

  load(deadline, 'api');
  timerCallback = undefined;
  await deadline.api('/batches/batch-ten/start', {method: 'POST', body: '{}'});
  assert.equal(fetchOptions.method, 'POST');
  assert.equal(fetchOptions.signal, undefined, 'task writes must keep existing timeout behavior');
  assert.equal(timerCallback, undefined);

  // api() tolerates invalid JSON; a deadline while reading a response body
  // must nevertheless fail the refresh instead of installing an empty snapshot.
  let bodyStarted;
  const readingBody = new Promise(resolve => {bodyStarted = resolve;});
  deadline.fetch = async (_url, {signal}) => ({
    status: 200, ok: true,
    json: () => new Promise((_resolve, reject) => {
      signal.addEventListener('abort', () => reject(new Error('body aborted')), {once: true});
      bodyStarted();
    }),
  });
  const bodyQuery = deadline.refreshQuery('/nodes');
  await readingBody;
  timerCallback();
  await assert.rejects(bodyQuery, /状态查询超时/);
  console.log('Refresh resilience: core data renders before slow policies/details; queries time out; writes unchanged.');
}

main().catch(error => {console.error(error); process.exitCode = 1;});
