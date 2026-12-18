// Episode browsing shares the normalized result API; it never mutates a run.
function episodeShell() {
  return `<div class="page-head"><div><div class="eyebrow">Episode Replay</div><h1>任务记录</h1><p>查看一次任务的策略执行过程、仿真视频与运行信息。</p></div></div>
    <div id="episode-source-tabs" aria-label="记录来源"><button type="button" class="button" data-episode-source="run">总台任务记录</button><button type="button" class="button" data-episode-source="archive">原工位池快照</button></div>
    <div data-snapshot-archive></div><section data-slot="episode-live" class="episode-panel" hidden></section><div class="episode-layout"><div class="episode-main" data-slot="episode-content"></div>
      <aside class="episode-side"><section class="episode-panel episode-picker"><div class="episode-panel-head"><h2>任务记录</h2><span data-slot="episode-record-count"></span></div>
        <div class="episode-picker-body"><label for="episode-batch">批次</label><div class="episode-batch-controls"><select id="episode-batch"><option value="">请选择批次</option></select>
        <button class="button danger episode-delete-batch" data-delete-batch-open disabled>删除批次</button></div>
        <label for="episode-task">任务</label><select id="episode-task" disabled><option value="">请选择任务</option></select></div>
        <div class="episode-record-list" data-slot="episode-record-list" aria-label="批次内的任务记录"></div>
        <div class="episode-record-nav"><button class="button secondary" data-episode-page="-1" disabled>上一组</button><span data-slot="episode-position">未选择记录</span><button class="button secondary" data-episode-page="1" disabled>下一组</button></div>
      </section><div data-slot="episode-info" class="episode-info"></div></aside></div>
    <dialog id="episode-delete-dialog" class="batch-dialog episode-delete-dialog"><h2 data-slot="delete-title">删除记录</h2><p data-slot="delete-message"></p><div class="form-actions"><button class="button quiet" data-delete-cancel>取消</button><button class="button danger" data-delete-confirm>永久删除</button></div></dialog>
    <dialog id="episode-image-dialog" class="episode-image-dialog" aria-label="图片预览"><img alt="放大图片预览" draggable="false"></dialog>`;
}

let liveEpisode = null;

function resetEpisodeSelection(batchId = null) {
  liveEpisode?.request?.abort();
  liveEpisode = null;
  state.episodeRequest?.abort();
  state.episodeRequest = null;
  pauseEpisodeVideos();
  state.episodeFramePlayers.clear();
  state.selectedEpisodeBatchId = batchId;
  state.selectedEpisodeTask = '';
  state.episodePage = 1;
  state.selectedEpisodeKey = null;
  state.selectedEpisodeData = null;
  state.selectedEpisodeReplay = null;
  state.episodeLoading = false;
  state.episodeReplayLoading = false;
  state.episodeError = '';
  state.episodeReplayView = 'messages';
}

function episodeRoute({replace = false} = {}) {
  const params = new URLSearchParams({view: 'episodes'});
  if (state.selectedEpisodeBatchId) params.set('batch', state.selectedEpisodeBatchId);
  if (state.selectedEpisodeTask) params.set('task', state.selectedEpisodeTask);
  if (liveEpisode) params.set('live', liveEpisode.run);
  else if (state.selectedEpisodeKey) params.set('episode', state.selectedEpisodeKey);
  history[replace ? 'replaceState' : 'pushState']({view: 'episodes'}, '', `#${params}`);
}

function episodeBatchName(id) {
  const batch = state.batches.find(row => row.batch_id === id);
  return batch?.name || batch?.batch_name || id || '未记录';
}

function episodeRecords() {
  return state.results.filter(row => row.identity?.batch_id === state.selectedEpisodeBatchId)
    .sort((a, b) => latestFirst({updated_at: a.finished_at || a.updated_at}, {updated_at: b.finished_at || b.updated_at}));
}

function episodeTaskRecords() {
  return episodeRecords().filter(row => !state.selectedEpisodeTask || row.task_name === state.selectedEpisodeTask);
}

let episodeLive = {batchId: null};
const activeEpisodeStates = new Set(['assigned', 'preparing', 'scene_ready', 'running']);

function episodeBatchIsActive() {
  const batch = state.batches.find(row => row.batch_id === state.selectedEpisodeBatchId);
  return ['running', 'queued', 'stopping'].includes(batch?.state);
}

function episodeLiveItems() {
  const id = state.selectedEpisodeBatchId;
  if (episodeLive.batchId === id && episodeLive.items) return episodeLive.items;
  return (state.batches.find(batch => batch.batch_id === id)?.items || []).filter(item => activeEpisodeStates.has(item.state));
}

function refreshEpisodeLive() {
  const id = state.selectedEpisodeBatchId;
  if (!id) return;
  if (liveEpisode?.batch === id) refreshLiveEpisode(liveEpisode);
  if (episodeLive.batchId !== id) episodeLive = {batchId: id, requestedAt: 0};
  const live = episodeLive;
  // The video has its own cursor. Other runs in the picker need less frequent updates.
  const interval = liveEpisode?.batch === id && !liveEpisode.finished ? 30000 : 3000;
  if (live.pending || Date.now() - live.requestedAt < interval) return;
  live.pending = true;
  live.requestedAt = Date.now();
  api(`/batches/${encodeURIComponent(id)}/live-progress`).then(data => {
    if (data.batch_id !== id) throw new Error('批次数据不匹配');
    live.items = data.items;
    live.error = '';
  }).catch(error => { live.error = error.message; }).finally(() => {
    live.pending = false;
    if (live !== episodeLive || id !== state.selectedEpisodeBatchId) return;
    if (!document.getElementById('view-episodes').classList.contains('active') ||
        new URLSearchParams(location.hash.slice(1)).get('source') === 'archive') return;
    renderEpisodePicker();
    renderEpisodeLive();
  });
}

function stepUsageText(row) {
  const notes = [];
  if (row.sim_step_source === 'frame') notes.push('最后记录帧');
  if (row.sim_step_source === 'policy') notes.push('策略记录');
  if (['task', 'manifest'].includes(row.step_limit_source)) notes.push('上限取自任务配置');
  return `${row.sim_step ?? '—'} / ${row.step_limit ?? '—'}` + (notes.length ? `（${notes.join('，')}）` : '');
}

function withRunBudget(row, item) {
  const result = {...row};
  if (Number.isSafeInteger(item?.sim_step) && item.sim_step >= 0 &&
      (!Number.isSafeInteger(row.sim_step) || item.sim_step > row.sim_step)) {
    result.sim_step = item.sim_step;
    result.sim_step_source = 'runtime';
  }
  if (row.step_limit_source !== 'runtime' && item?.step_limit > 0) {
    result.step_limit = item.step_limit;
    result.step_limit_source = item.step_limit_source || 'runtime';
  }
  return result;
}

function pythonUsageText(row) {
  if (row.python_calls == null || !row.python_call_limit) return '';
  return `${row.python_calls} / ${row.python_call_limit}` + (row.python_budget_exhausted ? '（已耗尽）' : '');
}

function pythonUsageLine(row) {
  const value = pythonUsageText(row);
  return value ? `<span class="sub">Python 调用 ${escapeHtml(value)}</span>` : '';
}

function episodeStepUsage(row) {
  // Older results may have a runtime limit only on the matching scheduler item.
  const id = row.identity || {};
  const batch = state.batches.find(b => b.batch_id === id.batch_id);
  const item = batch?.items?.find(i => i.simulation_run_id && i.simulation_run_id === id.simulation_run_id);
  return stepUsageText(withRunBudget(row, item));
}

function renderEpisodeLive() {
  const panel = document.querySelector('[data-slot="episode-live"]');
  const rows = episodeLiveItems().filter(row => !state.selectedEpisodeTask || row.task_name === state.selectedEpisodeTask);
  const error = episodeLive.batchId === state.selectedEpisodeBatchId && episodeLive.error;
  panel.hidden = !rows.length && !error;
  if (panel.hidden) return;
  const body = rows.map(row => {
    const source = row.step_limit_source === 'runtime' ? '仿真工位上报的步数上限'
      : ['task', 'manifest'].includes(row.step_limit_source) ? '工位尚未上报，暂用任务配置中的步数上限' : '暂无仿真步数上限';
    const step = `<span title="${source}">${escapeHtml(row.sim_step ?? '—')} / ${escapeHtml(row.step_limit ?? '—')}</span>`
      + (['task', 'manifest'].includes(row.step_limit_source) ? ' <small>任务配置</small>' : '');
    const phase = {start: '执行中', end: '已结束'}[row.tool_phase];
    const open = row.simulation_run_id ? `<button class="text-link" data-live-run="${escapeHtml(row.simulation_run_id)}">查看记录</button>` : '—';
    return `<tr><td>${escapeHtml(row.task_name)}</td><td>${escapeHtml(row.layout_id ?? '—')} / ${escapeHtml(row.seed ?? '—')}</td><td>${escapeHtml(workstationLabel(row))}</td><td>${tag(row.state)}</td><td>${step}</td><td>${escapeHtml(row.tool || '—')}${phase ? ' · ' + phase : ''}</td><td>${open}</td></tr>`;
  }).join('');
  const refreshText = liveEpisode && !liveEpisode.finished ? '画面每 5 秒刷新 · 列表每 30 秒刷新' : '每 5 秒刷新';
  const html = `<div class="episode-panel-head"><h2>实时执行进度</h2><span>${error ? '进度刷新失败 · ' + escapeHtml(error) : refreshText}</span></div><div class="table-scroll"><table><thead><tr><th>任务</th><th>布局 / Seed</th><th>工位</th><th>阶段</th><th>仿真步 / 上限</th><th>最近动作</th><th>执行记录</th></tr></thead><tbody>${body}</tbody></table></div>`;
  if (panel._html !== html) { panel.innerHTML = html; panel._html = html; }
}

function renderEpisodePicker() {
  const select = document.getElementById('episode-batch');
  const counts = new Map();
  for (const batch of state.batches) counts.set(batch.batch_id, 0);
  for (const row of state.results) {
    const id = row.identity?.batch_id;
    if (id) counts.set(id, (counts.get(id) || 0) + 1);
  }
  if (state.selectedEpisodeBatchId && !counts.has(state.selectedEpisodeBatchId)) counts.set(state.selectedEpisodeBatchId, 0);
  const options = `<option value="">请选择批次</option>${[...counts].map(([id, count]) => {
    const total = id === state.fullResultBatch ? ` · ${count} 条` : '';
    return `<option value="${escapeHtml(id)}">${escapeHtml(episodeBatchName(id))}${total}</option>`;
  }).join('')}`;
  if (select._options !== options) { select.innerHTML = options; select._options = options; }
  select.value = state.selectedEpisodeBatchId || '';
  const allRecords = episodeRecords();
  const taskSelect = document.getElementById('episode-task');
  const activeItems = episodeLiveItems();
  const taskNames = [...new Set([...allRecords, ...activeItems].map(row => row.task_name).concat(state.selectedEpisodeTask).filter(Boolean))]
    .sort((a, b) => a.localeCompare(b));
  const taskOptions = `<option value="">全部任务</option>${taskNames.map(name => {
    const count = allRecords.filter(row => row.task_name === name).length;
    const running = activeItems.filter(row => row.task_name === name).length;
    return `<option value="${escapeHtml(name)}">${escapeHtml(name)} · ${running ? running + ' 进行中 · ' : ''}${count} 条结果</option>`;
  }).join('')}`;
  if (taskSelect._options !== taskOptions) { taskSelect.innerHTML = taskOptions; taskSelect._options = taskOptions; }
  taskSelect.disabled = !taskNames.length;
  taskSelect.value = state.selectedEpisodeTask;
  const records = episodeTaskRecords();
  const pageSize = 10;
  const pageCount = Math.max(1, Math.ceil(records.length / pageSize));
  state.episodePage = Math.max(1, Math.min(state.episodePage, pageCount));
  const first = (state.episodePage - 1) * pageSize;
  const pageRecords = records.slice(first, first + pageSize);
  const list = document.querySelector('[data-slot="episode-record-list"]');
  const status = state.selectedEpisodeBatchId && episodeIndex.batchId === state.selectedEpisodeBatchId
    ? episodeIndex.error || (episodeIndex.pending ? '正在读取本批次记录…'
      : liveEpisode && !liveEpisode.finished ? '播放实时画面时暂停刷新已结束记录。' : '') : '';
  const html = pageRecords.map(row => {
    const key = episodeKey(row);
    const selected = key === state.selectedEpisodeKey;
    const verdict = resultVerdict(row.result);
    return `<div class="episode-record-row${selected ? ' selected' : ''}"><button class="episode-record${selected ? ' selected' : ''}" data-episode-open="${escapeHtml(key)}" aria-pressed="${selected}" title="${escapeHtml(row.result_id)}"><span class="episode-record-title"><strong>Seed ${escapeHtml(row.seed ?? '—')}${row.layout_id == null ? '' : ' · 布局 ' + escapeHtml(row.layout_id)}</strong>${tag(verdict)}</span><span class="episode-record-meta"><span>${escapeHtml(row.result_id || row.identity?.simulation_run_id || '运行记录')}</span><time>${escapeHtml(fmtTime(row.finished_at || row.updated_at))}</time></span><span class="episode-record-meta">仿真步 / 上限 ${escapeHtml(episodeStepUsage(row))}</span>${pythonUsageLine(row)}</button><button class="episode-record-delete" data-delete-episode="${escapeHtml(key)}" aria-label="删除 Seed ${escapeHtml(row.seed ?? '—')} 记录" title="删除任务记录">×</button></div>`;
  }).join('') || `<div class="episode-empty">${escapeHtml(status || (!state.selectedEpisodeBatchId ? '选择批次后，在这里选择任务。' : !state.selectedEpisodeTask ? '本批次暂无结果记录。' : '这个任务在所选批次中暂无结果记录。'))}</div>`;
  if (list._html !== html) { list.innerHTML = html; list._html = html; }
  if (list._selectedKey !== state.selectedEpisodeKey) {
    const selected = list.querySelector('.selected');
    list._selectedKey = selected ? state.selectedEpisodeKey : null;
    if (selected) {
      const listRect = list.getBoundingClientRect();
      const selectedRect = selected.getBoundingClientRect();
      list.scrollTop += selectedRect.top - listRect.top - (list.clientHeight - selectedRect.height) / 2;
    }
  }
  document.querySelector('[data-slot="episode-record-count"]').textContent = state.selectedEpisodeBatchId ? `${taskNames.length} 个任务 · ${records.length} 条记录` : '';
  document.querySelector('[data-delete-batch-open]').disabled = !state.selectedEpisodeBatchId || state.fullResultBatch !== state.selectedEpisodeBatchId;
  const last = Math.min(first + pageSize, records.length);
  document.querySelector('[data-slot="episode-position"]').textContent = records.length
    ? `第 ${state.episodePage} / ${pageCount} 组 · ${first + 1}–${last} 条`
    : '暂无记录';
  document.querySelector('[data-episode-page="-1"]').disabled = state.episodePage <= 1;
  document.querySelector('[data-episode-page="1"]').disabled = state.episodePage >= pageCount;
}

// The results tab has its own global index. A live view only needs this batch.
let episodeIndex = {};

function selectEpisodeRow(key) {
  const selected = state.results.find(row => episodeKey(row) === key);
  if (!selected) return;
  state.selectedEpisodeTask = selected.task_name || '';
  const position = episodeTaskRecords().findIndex(row => episodeKey(row) === key);
  if (position >= 0) state.episodePage = Math.floor(position / 10) + 1;
}

async function loadOlderEpisodes(batchId) {
  if (episodeIndex.batchId !== batchId) {
    episodeIndex.pending?.abort();
    episodeIndex = {batchId};
  }
  const index = episodeIndex;
  if (!batchId || index.pending || (liveEpisode?.batch === batchId && !liveEpisode.finished)) return;
  const batch = state.batches.find(row => row.batch_id === batchId);
  const progress = JSON.stringify([batch?.state, batch?.item_counts]);
  const ttl = episodeBatchIsActive() ? 20000 : 120000;
  if (!index.error && state.fullResultBatch === batchId && index.progress === progress && Date.now() - index.at < ttl) return;
  if (index.error && Date.now() - index.at < 5000) return;
  const request = new AbortController();
  const timer = setTimeout(() => request.abort(), 12000);
  index.pending = request;
  index.error = '';
  try {
    const data = await api(`/batches/${encodeURIComponent(batchId)}/results?summary=1`, {signal: request.signal});
    if (index !== episodeIndex || state.selectedEpisodeBatchId !== batchId ||
        !document.getElementById('view-episodes').classList.contains('active')) return;
    if (!Array.isArray(data.results)) throw new Error('任务记录列表不完整');
    const rows = data.results.filter(row => row.identity?.batch_id === batchId && !isOptimisticallyDeleted(row));
    state.results = state.results.filter(row => row.identity?.batch_id !== batchId && state.resultIndexKeys?.has(episodeKey(row))).concat(rows);
    if (state.fullResultBatch !== batchId && state.selectedEpisodeKey) selectEpisodeRow(state.selectedEpisodeKey);
    state.fullResultBatch = batchId;
    index.progress = progress;
  } catch {
    index.error = '本批次记录暂时无法读取，稍后自动重试。';
  } finally {
    clearTimeout(timer);
    index.pending = null;
    index.at = Date.now();
  }
  if (index === episodeIndex && state.selectedEpisodeBatchId === batchId &&
      document.getElementById('view-episodes').classList.contains('active')) renderEpisodePicker();
}

function renderEpisodePage() {
  const archive = new URLSearchParams(location.hash.slice(1)).get('source') === 'archive';
  const layout = document.querySelector('#view-episodes .episode-layout');
  layout.hidden = archive;
  layout.style.display = archive ? 'none' : '';
  for (const button of document.querySelectorAll('[data-episode-source]')) {
    button.setAttribute('aria-pressed', String(button.dataset.episodeSource === (archive ? 'archive' : 'run')));
  }
  const archiveSlot = document.querySelector('[data-snapshot-archive]');
  archiveSlot.hidden = !archive;
  if (archive) {
    document.querySelector('[data-slot="episode-live"]').hidden = true;
    mountCommandSnapshots(archiveSlot, 'archive');
    return;
  }
  if (!state.selectedEpisodeBatchId) {
    const firstBatchRecord = state.results.slice().sort((a, b) => latestFirst(
      {updated_at: a.finished_at || a.updated_at}, {updated_at: b.finished_at || b.updated_at},
    )).find(row => row.identity?.batch_id);
    state.selectedEpisodeBatchId = state.batches.find(batch => ['running', 'queued', 'stopping'].includes(batch.state))?.batch_id
      || firstBatchRecord?.identity?.batch_id || state.batches[0]?.batch_id || null;
  }
  loadOlderEpisodes(state.selectedEpisodeBatchId);
  refreshEpisodeLive();
  renderEpisodePicker();
  renderEpisodeLive();
  if (liveEpisode?.batch === state.selectedEpisodeBatchId) return;
  const main = document.querySelector('[data-slot="episode-content"]');
  const info = document.querySelector('[data-slot="episode-info"]');
  if (state.episodeLoading || state.episodeError || !state.selectedEpisodeData) {
    const signature = JSON.stringify([state.selectedEpisodeBatchId, state.selectedEpisodeKey, state.episodeLoading, state.episodeError]);
    if (main._placeholder !== signature || main._result) {
      main._placeholder = signature; main._result = null;
      const title = state.episodeLoading ? '正在读取任务记录' : state.episodeError ? '任务记录读取失败' : '请选择一条任务记录';
      const message = state.episodeLoading ? '正在加载策略执行过程和视频索引…' : state.episodeError || (state.selectedEpisodeBatchId ? '从右侧列表选择一条记录，查看执行过程与视频。' : '从右侧选择批次与记录，或从结果记录页面点击进入。');
      main.innerHTML = `<section class="episode-panel episode-blank" role="status"><div class="episode-blank-icon" aria-hidden="true">${state.episodeLoading ? '…' : state.episodeError ? '!' : '⌘'}</div><h2>${title}</h2><p>${escapeHtml(message)}</p>${state.episodeError ? `<button class="button secondary" data-episode-retry="${escapeHtml(state.selectedEpisodeKey)}">重新加载</button>` : ''}</section>`;
      info.innerHTML = '<section class="episode-panel"><div class="episode-panel-head"><h2>运行信息</h2></div><div class="episode-empty">选择任务记录后显示。</div></section>';
    }
    return;
  }
  if (main._result === state.selectedEpisodeData && main._replay === state.selectedEpisodeReplay) return;
  main._placeholder = null;
  main._result = state.selectedEpisodeData; main._replay = state.selectedEpisodeReplay;
  renderEpisodeDetail(state.selectedEpisodeData, state.selectedEpisodeReplay, main, info);
}

async function openEpisode(key, pushHistory = true) {
  if (!key || !key.includes('/')) return;
  liveEpisode?.request?.abort();
  liveEpisode = null;
  state.episodeRequest?.abort();
  pauseEpisodeVideos();
  const request = new AbortController();
  state.episodeRequest = request;
  loadEpisodeAssets().then(() => {
    if (state.episodeRequest === request && state.selectedEpisodeReplay) updateEpisodeReplay();
  }).catch(() => {});
  const [batchId, resultId] = key.split('/', 2);
  state.selectedEpisodeBatchId = batchId;
  selectEpisodeRow(key);
  state.selectedEpisodeKey = key;
  const cached = state.episodeCache.get(key);
  if (cached && Date.now() - cached.at < 30000) {
    state.episodeCache.delete(key);
    state.episodeCache.set(key, cached);
    state.selectedEpisodeData = cached.result;
    state.selectedEpisodeReplay = cached.replay;
    state.episodeLoading = false;
    state.episodeReplayLoading = false;
    state.episodeError = '';
    state.episodeReplayView = 'messages';
    if (pushHistory) episodeRoute();
    showView('episodes', {pushHistory: false});
    renderEpisodePage();
    return;
  }
  state.selectedEpisodeData = null; state.selectedEpisodeReplay = null;
  state.episodeLoading = true; state.episodeReplayLoading = false;
  state.episodeError = ''; state.episodeReplayView = 'messages';
  if (pushHistory) episodeRoute();
  showView('episodes', {pushHistory: false});
  const path = `/results/${encodeURIComponent(batchId)}/${encodeURIComponent(resultId)}`;
  const replayRequest = api(`${path}/replay`, {signal: request.signal}).catch(error => {
    return {available: false, reason: error.name === 'AbortError' ? '回放请求已取消。' : `策略回放暂时无法读取：${error.message}`, load_error: true};
  });
  try {
    const result = await api(path, {signal: request.signal});
    if (state.episodeRequest !== request) return;
    state.selectedEpisodeData = result;
    state.episodeLoading = false;
    state.episodeReplayLoading = true;
    renderEpisodePage();
    const replay = await replayRequest;
    if (state.episodeRequest !== request) return;
    state.selectedEpisodeReplay = replay;
    state.episodeReplayLoading = false;
    if (!replay.load_error && replay.events?.[0]?.type === 'user' && replay.events[0].source !== 'prompt.txt') {
      state.episodeCache.set(key, {result, replay, at: Date.now()});
      while (state.episodeCache.size > 4) state.episodeCache.delete(state.episodeCache.keys().next().value);
    }
    updateEpisodeReplay();
  } catch (error) {
    if (request.signal.aborted || state.episodeRequest !== request) return;
    state.episodeLoading = false; state.episodeReplayLoading = false; state.episodeError = error.message;
    renderEpisodePage();
  }
}

function openLiveEpisode(batch, run, pushHistory = true) {
  resetEpisodeSelection(batch);
  const item = episodeLiveItems().find(row => row.simulation_run_id === run);
  const live = {batch, run, item, revision: '', frames: [], requestedAt: 0, replay: false, finished: false};
  liveEpisode = live;
  state.selectedEpisodeTask = item?.task_name || '';
  const main = document.querySelector('[data-slot="episode-content"]');
  main._result = null;
  main._placeholder = null;
  main.innerHTML = `<section class="episode-panel"><div class="episode-panel-head"><h2>仿真画面</h2><span data-live-status role="status"></span></div>${framePlayerMarkup(0)}</section>
    <section class="episode-panel episode-tui-panel"><div class="episode-panel-head"><h2 data-live-title>策略执行记录</h2><button type="button" class="text-link" data-live-replay aria-expanded="false">查看策略记录</button></div><div class="episode-tui-content" data-live-history hidden tabindex="0"><div class="episode-tui-stream" data-live-entries></div></div></section>`;
  main.querySelector('.episode-frame-placeholder').textContent = '等待工位首帧';
  const toggle = main.querySelector('[data-live-replay]');
  toggle.addEventListener('click', () => {
    if (liveEpisode !== live || live.finished) return;
    live.replay = !live.replay;
    toggle.setAttribute('aria-expanded', String(live.replay));
    toggle.textContent = live.replay ? '收起策略记录' : '查看策略记录';
    main.querySelector('[data-live-history]').hidden = !live.replay;
    if (live.replay) loadEpisodeAssets().catch(() => {});
    live.request?.abort();
    live.request = null;
    live.revision = '';
    live.requestedAt = 0;
    refreshLiveEpisode(live);
  });
  document.querySelector('[data-slot="episode-info"]').replaceChildren();
  if (pushHistory) episodeRoute();
  showView('episodes', {pushHistory: false});
  refreshLiveEpisode(live);
}

async function refreshLiveEpisode(live) {
  if (live.finished || live.request || Date.now() - live.requestedAt < 4000) return;
  live.requestedAt = Date.now();
  const panel = document.querySelector('[data-slot="episode-content"]');
  const status = panel.querySelector('[data-live-status]');
  if (!status) return;
  const request = new AbortController();
  live.request = request;
  const timeout = setTimeout(() => request.abort(), live.replay ? 60000 : 15000);
  try {
    const url = `/batches/${encodeURIComponent(live.batch)}/live-progress/${encodeURIComponent(live.run)}?since=${encodeURIComponent(live.revision)}${live.replay ? '' : '&view=frames'}`;
    const data = await api(url, {signal: request.signal});
    if (liveEpisode !== live || live.request !== request) return;
    const item = data.item;
    panel.querySelector('[data-live-title]').textContent = `${item.task_name} · 布局 ${item.layout_id ?? '—'} · Seed ${item.seed ?? '—'}`;
    if (Array.isArray(data.frames)) {
      // The last observation may still be growing. Older servers always send a full timeline.
      live.frames = data.replace_from > 0
        ? live.frames.filter(frame => frame.observation_step < data.replace_from).concat(data.frames)
        : data.frames;
      applyEpisodeFrames(panel.querySelector('[data-frame-player]'), live.frames, true);
    }
    const published = data.registered && ['complete', 'none', 'partial', 'failed'].includes(data.video_status);
    if (published) {
      const key = `${live.batch}/${live.run}`;
      live.finished = true;
      state.episodeCache.delete(key);
      status.textContent = '已归档';
      const toggle = panel.querySelector('[data-live-replay]');
      toggle.dataset.episodeOpen = key;
      toggle.textContent = '已归档，查看完整回放';
      toggle.removeAttribute('aria-expanded');
      if (!live.frames.length) panel.querySelector('.episode-frame-placeholder').textContent = '仿真已结束，点击下方查看完整回放';
      state.fullResultBatch = null;
      loadOlderEpisodes(live.batch);
      return;
    }
    status.textContent = activeEpisodeStates.has(item.state) ? stateText(item.state)
      : item.last_error?.message || (data.registered ? '视频回传中' : stateText(item.state));
    if (data.pending_request) {
      const seconds = Math.max(0, Math.floor(Date.now() / 1000 - data.pending_request.started_at));
      status.textContent = `等待第 ${data.pending_request.request} 次模型回复 · ${seconds} 秒`;
    }
    if (!live.replay || !data.replay) {
      if (data.revision) live.revision = data.revision;
      return;
    }
    const stream = panel.querySelector('[data-live-entries]');
    const groups = replayGroups(data.replay.events || []);
    const firstPrompt = groups.findIndex(row => row.type === 'user');
    for (const [index, row] of groups.entries()) {
      const previous = stream.children[index];
      const signature = JSON.stringify(row);
      if (previous?._entry === signature) continue;
      const fragment = document.createElement('template');
      fragment.innerHTML = renderReplayEntry(row, index, index === firstPrompt);
      const entry = fragment.content.firstElementChild;
      entry._entry = signature;
      if (previous) {
        const folds = new Map([...previous.querySelectorAll('details')].map((fold, i) => [i + fold.className, fold.open]));
        entry.querySelectorAll('details').forEach((fold, i) => { fold.open = folds.get(i + fold.className) === true; });
        previous.querySelectorAll('[data-frame-player]').forEach(p => state.episodeFramePlayers.delete(p.dataset.framePlayer));
        previous.replaceWith(entry);
      } else stream.append(entry);
    }
    while (stream.children.length > groups.length) stream.lastElementChild.remove();
    for (const player of stream.querySelectorAll('details[open] > [data-frame-player]')) {
      applyEpisodeFrames(player, live.frames.filter(f => String(f.observation_step) === player.dataset.observationStep));
    }
    live.revision = data.revision;
  } catch (error) {
    if (liveEpisode === live && live.request === request) status.textContent = `刷新失败，正在重试 · ${error.message}`;
  } finally {
    clearTimeout(timeout);
    if (live.request === request) live.request = null;
  }
}

function renderEpisodeVideos(result) {
  const videos = (result.artifacts || []).filter(row => row.kind === 'video');
  const cameras = [['head', '头部视角'], ['left_wrist', '左腕视角'], ['right_wrist', '右腕视角']];
  return cameras.map(([camera, label]) => {
    const video = videos.find(row => row.camera === camera || (!row.camera && new RegExp(`(?:^|_)cam_${camera}(?:_|\\.)`).test(row.source_filename || row.filename)));
    return `<figure class="episode-camera"><figcaption><span class="episode-camera-dot"></span>${label}<small>${video ? '已收集' : '暂无视频'}</small></figcaption>${video ? `<video class="episode-video" aria-label="${label}视频" controls controlslist="noplaybackrate" preload="metadata" playsinline src="${escapeHtml(artifactUrl(result, video))}"></video><div class="episode-media-error hidden" role="status">视频无法播放，可下载查看。<a href="${escapeHtml(artifactUrl(result, video))}" download>下载视频</a></div>` : '<div class="episode-video-placeholder"><span aria-hidden="true">▷</span><strong>该视角暂无视频</strong></div>'}</figure>`;
  }).join('');
}

function previewRecordedFirstFrame(video) {
  // Older Isaac recordings can begin with a dark grayscale material-loading frame.
  const canvas = document.createElement('canvas');
  canvas.width = 32;
  canvas.height = 24;
  const ctx = canvas.getContext('2d', {willReadFrequently: true});
  function colors() {
    if (!ctx || !video.videoWidth || video.readyState < 2) return null;
    try {
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const pixels = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
      let brightness = 0, chroma = 0;
      for (let i = 0; i < pixels.length; i += 4) {
        const [r, g, b] = pixels.subarray(i, i + 3);
        brightness += (r + g + b) / 3;
        chroma += Math.max(r, g, b) - Math.min(r, g, b);
      }
      return {brightness: brightness / (pixels.length / 4), chroma: chroma / (pixels.length / 4)};
    } catch { return null; }
  }
  function ready() {
    if (!video.paused || video.currentTime > 0 || !(video.duration > 0.05)) return;
    const first = colors();
    if (!first || first.chroma > 3 || first.brightness > 70) return;
    // Native recordings are 25 fps. Leave normal footage and manual scrubbing alone.
    const nextTime = 0.05;
    video.addEventListener('seeked', () => {
      if (!video.paused || Math.abs(video.currentTime - nextTime) > 0.01) return;
      const next = colors();
      if (!next || next.chroma <= first.chroma + 3 || next.brightness <= first.brightness + 8) video.currentTime = 0;
    }, {once: true});
    video.currentTime = nextTime;
  }
  if (video.readyState >= 2) ready();
  else video.addEventListener('loadeddata', ready, {once: true});
}

function renderOpeningPreview(replay) {
  const first = replay?.events?.[0];
  if (first?.type !== 'user' || first.source === 'prompt.txt') return '';
  const task = String(first.text || '').split(/^## Task[ \t]*\r?$/m).pop().trim();
  if (!/^(?:PREVIEW ONLY:|First memorize (?:the order on the white card|the tray arrangement)\b)/i.test(task)) return '';
  const images = renderReplayImages(first.images);
  if (!images) return '';
  return `<details class="episode-prompt-fold" open><summary>开场预览 · 模型首轮输入</summary><div class="episode-tui-entry"><p>${escapeHtml(task)}</p>${images}</div></details>`;
}

function updateEpisodeReplay() {
  const panel = document.querySelector('[data-slot="episode-replay"]');
  if (!panel || !state.selectedEpisodeData) return;
  if (state.episodeReplayLoading) {
    panel.innerHTML = '<div class="episode-tui-empty" role="status"><strong>正在加载策略执行过程</strong><span>任务信息和仿真视频已就绪。</span></div>';
    return;
  }
  const replay = state.selectedEpisodeReplay;
  try {
    const preview = document.querySelector('[data-slot="episode-opening-preview"]');
    if (preview) preview.innerHTML = renderOpeningPreview(replay);
    panel.innerHTML = renderReplay(replay) + (replay?.load_error ? `<button class="button secondary" data-episode-retry="${escapeHtml(state.selectedEpisodeKey)}">重试加载回放</button>` : '');
  } catch (error) {
    const message = `策略交互记录无法显示：${error.message || '数据格式异常'}`;
    if (state.selectedEpisodeReplay) state.selectedEpisodeReplay.load_error = true;
    state.episodeCache.delete(state.selectedEpisodeKey);
    panel.innerHTML = `<div class="episode-tui-empty"><strong>策略交互记录暂时无法显示</strong><span>${escapeHtml(message)} 任务结果和仿真视频仍可查看。</span></div><button class="button secondary" data-episode-retry="${escapeHtml(state.selectedEpisodeKey)}">重试加载回放</button>`;
  }
}

function renderEpisodeDetail(result, replay, main, info) {
  const identity = result.identity || {};
  const version = policyVersion(result.policy_code);
  const verdict = resultVerdict(result.result);
  const scoreLog = (result.artifacts || []).find(file => file.filename === 'score_diagnostics.jsonl');
  const runId = result.result_id || identity.simulation_run_id || '—';
  main.innerHTML = `<section class="episode-panel"><div class="episode-panel-head"><h2>仿真视频</h2><span>三个视角 · 独立播放</span></div><div data-slot="episode-opening-preview"></div><div class="episode-video-grid">${renderEpisodeVideos(result)}</div></section>
    <section class="episode-panel episode-tui-panel"><div class="episode-panel-head episode-tui-head"><div class="episode-tui-heading"><h2><span class="episode-task-name">${escapeHtml(result.task_name || '未记录任务名')}</span><span class="episode-seed">Seed ${escapeHtml(result.seed ?? '—')}</span></h2><p title="${escapeHtml(runId)}">${escapeHtml(runId)}</p></div>${tag(verdict)}</div><div class="episode-tui-content" data-slot="episode-replay" tabindex="0" aria-label="策略执行内容"></div></section>`;
  const kv = [
    ['任务', result.task_name || '未记录'], ['Seed', result.seed ?? '—'], ['布局', result.layout_id ?? '未记录'],
    ['批次', episodeBatchName(identity.batch_id)], ['策略服务', result.policy_id || '未记录'],
    ['策略版本', version?.summary || '未记录', version?.detail],
    ['GPU / 工位', identity.workstation_id ? workstationLabel(identity) : '未记录'],
    ['仿真步 / 上限', episodeStepUsage(result)],
    ...(pythonUsageText(result) ? [['Python 调用 / 上限', pythonUsageText(result)]] : []),
    ['运行时长', result.duration_seconds == null ? '未记录' : `${Number(result.duration_seconds).toFixed(1)} 秒`],
    ['开始时间', result.episode_started_at || result.started_at ? fmtTime(result.episode_started_at || result.started_at) : '未记录'], ['完成时间', result.finished_at ? fmtTime(result.finished_at) : '未记录'],
  ];
  info.innerHTML = `<section class="episode-panel"><div class="episode-panel-head episode-runtime-head"><h2>运行信息</h2>${tag(verdict)}</div><div class="episode-kv">${kv.map(([label, value, title]) => `<div><span>${label}</span><strong${title ? ` title="${escapeHtml(title)}"` : ''}>${escapeHtml(value)}</strong></div>`).join('')}</div></section>
    <section class="episode-panel episode-result-panel"><div class="episode-panel-head"><h2>仿真结果数据</h2>${scoreLog ? `<a class="text-link" href="${escapeHtml(artifactUrl(result, scoreLog))}" download>下载评分明细</a>` : ''}</div><div class="episode-result-data">${renderResultValue(result.result || {})}</div></section>`;
  const commands = document.createElement('div');
  main.prepend(commands);
  mountCommandSnapshots(commands, 'run', identity.batch_id, runId);
  updateEpisodeReplay();
  main.querySelectorAll('video').forEach(video => {
    previewRecordedFirstFrame(video);
    video.addEventListener('error', () => video.nextElementSibling.classList.remove('hidden'));
  });
}

function restoreViewFromLocation() {
  const params = new URLSearchParams(location.hash.slice(1));
  const key = params.get('episode');
  const view = params.get('view') || 'overview';
  if (view === 'snapshots') {
    params.set('view', 'episodes');
    if (params.has('run')) params.set('episode', params.get('batch') + '/' + params.get('run'));
    else params.set('source', 'archive');
    history.replaceState({}, '', '#' + params);
    return restoreViewFromLocation();
  }
  if (view === 'episodes' && params.get('source') === 'archive') {
    showView('episodes', {pushHistory:false});
    return;
  }
  if (view === 'episodes') {
    if (params.get('live') && params.get('batch')) { openLiveEpisode(params.get('batch'), params.get('live'), false); return; }
    state.selectedEpisodeTask = params.get('task') || '';
    if (key) { openEpisode(key, false); return; }
    resetEpisodeSelection(params.get('batch'));
    state.selectedEpisodeTask = params.get('task') || '';
  }
  showView(view, {pushHistory: false});
}
