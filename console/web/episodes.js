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

function pauseEpisodeVideos() {
  document.querySelectorAll('#view-episodes video').forEach(video => video.pause());
}

function resetEpisodeSelection(batchId = null) {
  state.episodeRequest?.abort();
  state.episodeRequest = null;
  pauseEpisodeVideos();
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
  if (state.selectedEpisodeKey) params.set('episode', state.selectedEpisodeKey);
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
  if (episodeLive.batchId !== id) episodeLive = {batchId: id, requestedAt: 0};
  const live = episodeLive;
  if (live.pending || Date.now() - live.requestedAt < 3000) return;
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

function renderEpisodeLive() {
  const panel = document.querySelector('[data-slot="episode-live"]');
  const rows = episodeLiveItems().filter(row => !state.selectedEpisodeTask || row.task_name === state.selectedEpisodeTask);
  const error = episodeLive.batchId === state.selectedEpisodeBatchId && episodeLive.error;
  panel.hidden = !rows.length && !error;
  if (panel.hidden) return;
  const body = rows.map(row => {
    const step = row.sim_step == null ? '—' : `${escapeHtml(row.sim_step)}${row.step_limit ? ' / ' + escapeHtml(row.step_limit) : ''}`;
    const phase = {start: '执行中', end: '已结束'}[row.tool_phase];
    return `<tr><td>${escapeHtml(row.task_name)}</td><td>${escapeHtml(row.layout_id ?? '—')} / ${escapeHtml(row.seed ?? '—')}</td><td>${escapeHtml(workstationLabel(row))}</td><td>${tag(row.state)}</td><td>${step}</td><td>${escapeHtml(row.tool || '—')}${phase ? ' · ' + phase : ''}</td></tr>`;
  }).join('');
  const html = `<div class="episode-panel-head"><h2>实时执行进度</h2><span>${error ? '进度刷新失败 · ' + escapeHtml(error) : '每 5 秒刷新'}</span></div><div class="table-scroll"><table><thead><tr><th>任务</th><th>布局 / Seed</th><th>工位</th><th>阶段</th><th>仿真步 / 上限</th><th>最近动作</th></tr></thead><tbody>${body}</tbody></table></div>`;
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
  const options = `<option value="">请选择批次</option>${[...counts].map(([id, count]) => `<option value="${escapeHtml(id)}">${escapeHtml(episodeBatchName(id))} · ${count} 条</option>`).join('')}`;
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
  const html = pageRecords.map(row => {
    const key = episodeKey(row);
    const selected = key === state.selectedEpisodeKey;
    const verdict = row.result?.success === true ? 'succeeded' : row.result?.success === false ? 'failed' : 'unknown';
    return `<div class="episode-record-row${selected ? ' selected' : ''}"><button class="episode-record${selected ? ' selected' : ''}" data-episode-open="${escapeHtml(key)}" aria-pressed="${selected}" title="${escapeHtml(row.result_id)}"><span class="episode-record-title"><strong>Seed ${escapeHtml(row.seed ?? '—')}${row.layout_id == null ? '' : ' · 布局 ' + escapeHtml(row.layout_id)}</strong>${tag(verdict)}</span><span class="episode-record-meta"><span>${escapeHtml(row.result_id || row.identity?.simulation_run_id || '运行记录')}</span><time>${escapeHtml(fmtTime(row.finished_at || row.updated_at))}</time></span><small class="episode-command-badge" data-snapshot-badge="${escapeHtml(key)}">正在检查命令记录…</small></button><button class="episode-record-delete" data-delete-episode="${escapeHtml(key)}" aria-label="删除 Seed ${escapeHtml(row.seed ?? '—')} 记录" title="删除任务记录">×</button></div>`;
  }).join('') || `<div class="episode-empty">${!state.selectedEpisodeBatchId ? '选择批次后，在这里选择任务。' : !state.selectedEpisodeTask ? '选择任务后查看已有记录。' : '这个任务在所选批次中暂无结果记录。'}</div>`;
  if (list._html !== html) { list.innerHTML = html; list._html = html; }
  updateCommandBadges(list);
  if (list._selectedKey !== state.selectedEpisodeKey) {
    list._selectedKey = state.selectedEpisodeKey;
    const selected = list.querySelector('.selected');
    if (selected) {
      const listRect = list.getBoundingClientRect();
      const selectedRect = selected.getBoundingClientRect();
      list.scrollTop += selectedRect.top - listRect.top - (list.clientHeight - selectedRect.height) / 2;
    }
  }
  document.querySelector('[data-slot="episode-record-count"]').textContent = state.selectedEpisodeBatchId ? `${taskNames.length} 个任务 · ${records.length} 条记录` : '';
  document.querySelector('[data-delete-batch-open]').disabled = !state.selectedEpisodeBatchId;
  const last = Math.min(first + pageSize, records.length);
  document.querySelector('[data-slot="episode-position"]').textContent = records.length
    ? `第 ${state.episodePage} / ${pageCount} 组 · ${first + 1}–${last} 条`
    : '暂无记录';
  document.querySelector('[data-episode-page="-1"]').disabled = state.episodePage <= 1;
  document.querySelector('[data-episode-page="1"]').disabled = state.episodePage >= pageCount;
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
  refreshEpisodeLive();
  renderEpisodePicker();
  renderEpisodeLive();
  if (!state.selectedEpisodeKey && (state.selectedEpisodeTask || !episodeBatchIsActive())) {
    const firstRecord = episodeTaskRecords()[0];
    if (firstRecord) {
      openEpisode(episodeKey(firstRecord), false);
      episodeRoute({replace: true});
      return;
    }
  }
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
  state.episodeRequest?.abort();
  pauseEpisodeVideos();
  const request = new AbortController();
  state.episodeRequest = request;
  const [batchId, resultId] = key.split('/', 2);
  const records = state.results.filter(row => row.identity?.batch_id === batchId &&
      (!state.selectedEpisodeTask || row.task_name === state.selectedEpisodeTask))
    .sort((a, b) => latestFirst({updated_at: a.finished_at || a.updated_at}, {updated_at: b.finished_at || b.updated_at}));
  const recordIndex = records.findIndex(row => episodeKey(row) === key);
  if (recordIndex >= 0) state.episodePage = Math.floor(recordIndex / 10) + 1;
  state.selectedEpisodeBatchId = batchId;
  const selected = state.results.find(row => episodeKey(row) === key);
  if (selected?.task_name) state.selectedEpisodeTask = selected.task_name;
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
    if (!replay.load_error) {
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

function renderEpisodeVideos(result) {
  const videos = (result.artifacts || []).filter(row => row.kind === 'video');
  const cameras = [['head', '头部视角'], ['left_wrist', '左腕视角'], ['right_wrist', '右腕视角']];
  return cameras.map(([camera, label]) => {
    const video = videos.find(row => row.camera === camera || (!row.camera && new RegExp(`(?:^|_)cam_${camera}(?:_|\\.)`).test(row.source_filename || row.filename)));
    return `<figure class="episode-camera"><figcaption><span class="episode-camera-dot"></span>${label}<small>${video ? '已收集' : '暂无视频'}</small></figcaption>${video ? `<video class="episode-video" aria-label="${label}视频" controls controlslist="noplaybackrate" preload="metadata" playsinline src="${escapeHtml(artifactUrl(result, video))}"></video><div class="episode-media-error hidden" role="status">视频无法播放，可下载查看。<a href="${escapeHtml(artifactUrl(result, video))}" download>下载视频</a></div>` : '<div class="episode-video-placeholder"><span aria-hidden="true">▷</span><strong>该视角暂无视频</strong></div>'}</figure>`;
  }).join('');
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
  const verdict = result.result?.success === true ? 'succeeded' : result.result?.success === false ? 'failed' : 'unknown';
  const runId = result.result_id || identity.simulation_run_id || '—';
  main.innerHTML = `<section class="episode-panel"><div class="episode-panel-head"><h2>仿真视频</h2><span>三个视角 · 独立播放</span></div><div class="episode-video-grid">${renderEpisodeVideos(result)}</div></section>
    <section class="episode-panel episode-tui-panel"><div class="episode-panel-head episode-tui-head"><div class="episode-tui-heading"><h2><span class="episode-task-name">${escapeHtml(result.task_name || '未记录任务名')}</span><span class="episode-seed">Seed ${escapeHtml(result.seed ?? '—')}</span></h2><p title="${escapeHtml(runId)}">${escapeHtml(runId)}</p></div>${tag(verdict)}</div><div class="episode-tui-content" data-slot="episode-replay" tabindex="0" aria-label="策略执行内容"></div></section>`;
  const kv = [
    ['任务', result.task_name || '未记录'], ['Seed', result.seed ?? '—'], ['布局', result.layout_id ?? '未记录'],
    ['批次', episodeBatchName(identity.batch_id)], ['策略服务', result.policy_id || '未记录'],
    ['GPU / 工位', identity.workstation_id ? workstationLabel(identity) : '未记录'],
    ['运行时长', result.duration_seconds == null ? '未记录' : `${Number(result.duration_seconds).toFixed(1)} 秒`],
    ['开始时间', result.episode_started_at || result.started_at ? fmtTime(result.episode_started_at || result.started_at) : '未记录'], ['完成时间', result.finished_at ? fmtTime(result.finished_at) : '未记录'],
  ];
  info.innerHTML = `<section class="episode-panel"><div class="episode-panel-head episode-runtime-head"><h2>运行信息</h2>${tag(verdict)}</div><div class="episode-kv">${kv.map(([label, value]) => `<div><span>${label}</span><strong>${escapeHtml(value)}</strong></div>`).join('')}</div></section>
    <section class="episode-panel episode-result-panel"><div class="episode-panel-head"><h2>仿真结果数据</h2></div><div class="episode-result-data">${renderResultValue(result.result || {})}</div></section>`;
  const commands = document.createElement('div');
  main.prepend(commands);
  mountCommandSnapshots(commands, 'run', identity.batch_id, runId);
  updateEpisodeReplay();
  main.querySelectorAll('video').forEach(video => video.addEventListener('error', () => {
    video.nextElementSibling.classList.remove('hidden');
  }));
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
    state.selectedEpisodeTask = params.get('task') || '';
    if (key) { openEpisode(key, false); return; }
    resetEpisodeSelection(params.get('batch'));
    state.selectedEpisodeTask = params.get('task') || '';
  }
  showView(view, {pushHistory: false});
}
