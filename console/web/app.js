const labels = {overview: '运行总览', policies: '策略服务', batches: '创建任务', results: '结果记录', episodes: '任务记录', settings: '节点状态'};
const state = {nodes: [], policies: [], policyCatalog: [], policyGpuResources: [], policyGpuError: '', workstationPool: {configured: 1, registered: 0, occupied: 0}, taskGroups: {}, batches: [], batchDataFresh: true, batchDataError: '', batchStatuses: {}, batchMetrics: {}, results: [], resultsAt: 0, resultsLoading: false, taskCatalogLoaded: false, resultsPage: 1, currentItemsPage: 1, episodePage: 1, selectedEpisodeTask: '', optimisticDeletedBatches: new Set(), optimisticDeletedRecords: new Set(), selectedBatchId: null, selectedPolicyId: null, selectedEpisodeBatchId: null, selectedEpisodeKey: null, selectedEpisodeData: null, selectedEpisodeReplay: null, episodeCache: new Map(), episodeRequest: null, episodeLoading: false, episodeReplayLoading: false, episodeError: '', episodeReplayView: 'messages', episodeFramePlayers: new Map(), episodeFramePlayerIndex: 0, busy: false, catalogAt: 0, catalogLoading: false, refreshAt: {}, apiHealth: null};
let savingPoolSize = false;
let renderedGpuCards = '';
let activeEpisodeFramePlayer = null;
let scrollInteractionAt = 0;
let refreshAfterCurrent = false;
let episodeAssetsPromise = null;
const MAX_ITEM_ATTEMPT_COUNT = 4;
const ACTIVE_WORKSTATION_STATES = new Set(['reserved', 'preparing', 'scene_ready', 'running', 'cleaning']);
const REFRESH_TTL = {policies: 15000, policyResources: 15000, health: 30000, results: 20000};

function refreshDue(key, now = Date.now()) {
  return now - (state.refreshAt[key] || 0) >= (REFRESH_TTL[key] || 0);
}

const escapeHtml = value => String(value ?? '').replace(/[&<>"']/g, char => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[char]));
const fmtMib = value => value == null ? '—' : value >= 1024 ? `${(value / 1024).toFixed(1)} GiB` : `${Math.round(value)} MiB`;
const fmtDuration = value => value == null || !Number.isFinite(Number(value)) ? '暂无数据' : `${Number(value).toFixed(1)} 秒`;
const fmtTokens = value => value == null || !Number.isFinite(Number(value)) ? '暂无数据' : Number(value).toLocaleString('zh-CN');
const fmtCost = value => value == null || !Number.isFinite(Number(value)) ? '暂无数据' : `$${Number(value).toFixed(4)}`;
const fmtTime = value => {
  if (!value) return '—';
  const date = new Date(value);
  return Number.isNaN(date.valueOf()) ? value : date.toLocaleString('zh-CN', {hour12: false});
};
const stateLabels = {
  online: '在线', offline: '离线', degraded: '降级', idle: '空闲', assigned: '已分配', reserved: '已预留', preparing: '环境准备中',
  unregistered: '待接入',
  scene_ready: '场景准备完毕', running: '策略服务运行中', occupied: '已占用', cleaning: '清理中', error: '异常', exception: '异常', draft: '草稿', queued: '待分配', stopping: '停止中',
  stopped: '已停止', paused: '已停止', completed: '已完成', cancelled: '已停止', not_started: '未启动', succeeded: '成功', failed: '失败',
  interrupted: '异常', absent: '未运行', unavailable: '不可用', ready: '就绪', registered: '已登记',
  reconciling: '对账中', model_quota: '模型额度不足',
  complete: '已完成', partial: '部分完成', pending: '待上传', uploading: '上传中', uploaded: '已上传',
  none: '无视频', unknown: '未知',
};
const stateClass = value => ({online: 'online', idle: 'idle', ready: 'ready', assigned: 'assigned', succeeded: 'completed', completed: 'completed',
  running: 'running', occupied: 'running', reserved: 'running', preparing: 'running', scene_ready: 'running', stopping: 'running', queued: 'queued', draft: 'queued',
  paused: 'paused', stopped: 'paused', partial: 'paused', failed: 'failed', interrupted: 'error', error: 'error', exception: 'error', offline: 'failed',
  degraded: 'paused', cancelled: 'paused', model_quota: 'error'})[value] || 'queued';
const stateText = value => stateLabels[value] || value || '未知';
const tag = value => `<span class="status-text ${stateClass(value)}">${escapeHtml(stateText(value))}</span>`;
const policyReady = policy => policy.scheduler_state === 'ready' && policy.access_registered;
const taskGroupLabels = {generalization: '泛化任务', memory: '记忆任务', precision: '精细操作', 'long-horizon': '长时序任务', open: '开放任务', 'custom-open': '自定义开放任务',
  'beyond-contact': '接触与协作', 'beyond-sequence': '时序与结构', 'beyond-information': '主动观察与决策'};

async function api(path, options = {}) {
  const response = await fetch(`/api${path}`, {
    ...options,
    headers: {'Accept': 'application/json', ...(options.body ? {'Content-Type': 'application/json'} : {}), ...options.headers},
  });
  const payload = response.status === 204 ? {} : await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = payload.error || {};
    throw new Error(error.message || `HTTP ${response.status}`);
  }
  return payload;
}
const post = (path, body = {}) => api(path, {method: 'POST', body: JSON.stringify(body)});

function toast(message, error = false) {
  const node = document.getElementById('toast');
  node.textContent = message;
  node.style.background = error ? '#452b2a' : '';
  node.style.borderColor = error ? '#704341' : '';
  node.classList.add('show');
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => node.classList.remove('show'), 4200);
}

function showView(name, {pushHistory = true} = {}) {
  if (!labels[name]) name = 'overview';
  if (name !== 'episodes') pauseEpisodeVideos();
  if (pushHistory) {
    const params = new URLSearchParams({view: name});
    if (name === 'batches' && state.benchmarkId) params.set('benchmark', `${state.benchmarkId}/${state.benchmarkVersion}`);
    if (name === 'episodes') {
      if (state.selectedEpisodeBatchId) params.set('batch', state.selectedEpisodeBatchId);
      if (liveEpisode) params.set('live', liveEpisode.run);
      else if (state.selectedEpisodeKey) params.set('episode', state.selectedEpisodeKey);
    }
    history.pushState({view: name}, '', `#${params}`);
  }
  document.querySelectorAll('.view').forEach(view => view.classList.toggle('active', view.id === `view-${name}`));
  document.querySelectorAll('.nav button[data-view]').forEach(button => button.classList.toggle('active', button.dataset.view === name));
  document.getElementById('crumb-current').textContent = labels[name] || name;
  if (name === 'results') renderResults();
  if (name === 'episodes') renderEpisodePage();
  if (name === 'episodes' && new URLSearchParams(location.hash.slice(1)).get('source') !== 'archive') {
    loadEpisodeAssets().then(() => {
      if (document.getElementById('view-episodes').classList.contains('active') && state.selectedEpisodeReplay) updateEpisodeReplay();
    }).catch(() => {});
  }
  if (name === 'policies') refreshPolicyCatalog();
  if (name === 'batches') {
    renderWorkstationProfiles();
    const requested = new URLSearchParams(location.hash.slice(1)).get('benchmark');
    if (!pushHistory && requested && /^[\w.-]+\/[\w.-]+$/.test(requested)) changeBenchmark(requested);
  }
  if (name === 'batches' && !state.taskCatalogLoaded) refreshTaskCatalog();
  if ((name === 'results' || name === 'episodes') && Date.now() - state.resultsAt > 5000) {
    if (state.busy) refreshAfterCurrent = true;
    else refreshAll();
  }
  window.scrollTo({top: 0, behavior: 'smooth'});
}

function loadEpisodeAssets() {
  if (window.marked && window.hljs?.getLanguage('python')) return Promise.resolve();
  if (episodeAssetsPromise) return episodeAssetsPromise;
  const loadScript = src => new Promise((resolve, reject) => {
    const script = document.createElement('script');
    script.src = src;
    script.async = false;
    script.onload = resolve;
    script.onerror = () => { script.remove(); reject(new Error(`无法加载 ${src}`)); };
    document.head.append(script);
  });
  episodeAssetsPromise = loadScript('/vendor/marked.min.js')
    .then(() => loadScript('/vendor/highlight.min.js'))
    .then(() => loadScript('/vendor/python.min.js'))
    .catch(error => { episodeAssetsPromise = null; throw error; });
  return episodeAssetsPromise;
}

function pauseEpisodeVideos() {
  document.querySelectorAll('video').forEach(video => video.pause());
  if (!activeEpisodeFramePlayer) return;
  clearTimeout(activeEpisodeFramePlayer.timer);
  cancelAnimationFrame(activeEpisodeFramePlayer.animationFrame);
  const button = activeEpisodeFramePlayer.element.querySelector('[data-frame-play]');
  if (button) button.textContent = '播放';
  activeEpisodeFramePlayer.element.dataset.playing = 'false';
  activeEpisodeFramePlayer = null;
}

function renderShell() {
  document.getElementById('view-overview').innerHTML = `
    <div class="page-head"><div><div class="eyebrow">Simulation Operations</div><h1>运行总览</h1><p>节点资源、工位占用与当前批次状态。</p></div><button class="button secondary" data-refresh>刷新状态</button></div>
    <div class="metrics" data-slot="metrics"></div>
    <div class="overview-stack">
      <section class="section"><div class="section-head"><h2>仿真资源</h2><button class="text-link" data-go="settings">节点详情</button></div>
        <div class="section-body">
          <div class="resource-summary">
            <div class="meta"><label>211 策略服务显存</label><strong data-slot="policy-memory">—</strong><div class="memory"><i data-slot="policy-memory-bar"></i></div></div>
            <div class="meta"><label>工位状态</label><strong class="station-counts" data-slot="station-counts">—</strong></div>
          </div>
          <div data-slot="custom-memory"></div>
          <details class="station-details"><summary>工位明细</summary><div class="stations" data-slot="station-details" tabindex="0" aria-label="各 GPU 的工位明细"></div></details>
          <div class="gpu-config-heading"><div><h3>63 GPU 配置</h3><small data-slot="active-workstation-profile"></small></div>
            <div class="gpu-config-tools"><div class="form-actions"><span>每卡默认工位</span><div data-slot="default-pool-size"></div></div>
            <form id="save-workstation-profile"><input name="profile_name" aria-label="GPU 配置名称" placeholder="配置名称" maxlength="64" required><button type="submit" class="button secondary">保存配置</button></form></div>
          </div>
          <div class="gpu-config-grid" data-slot="processes"></div>
        </div></section>
      <section class="section current-items-section"><div class="section-head current-items-head"><div><h2>任务记录</h2><select class="batch-selector current-batch-selector" data-slot="current-batch-selector" aria-label="选择运行总览批次"></select><div class="current-batch-caption" data-slot="current-batch-caption"></div></div><div class="form-actions"><span class="current-batch-actions" data-slot="current-batch-actions"></span><button class="text-link" data-go="batches">批次详情</button></div></div><div class="table-scroll"><table class="current-items-table"><thead><tr><th>任务</th><th>进度</th><th title="成功局数 / 已判定成功或失败的局数">成功率</th><th title="按已返回分数的局统计，每局满分 100">分数</th><th>状态</th><th>平均仿真耗时</th><th>平均推理耗时</th><th>Token 输入量</th><th>Token 成本</th><th>操作</th></tr></thead><tbody data-slot="current-items"></tbody></table></div><div class="current-items-pagination" data-slot="current-items-pagination"></div></section>
    </div>`;
  document.getElementById('view-policies').innerHTML = `
    <div class="page-head"><div><div class="eyebrow">Policy Access</div><h1>策略服务</h1><p>查看已登记的可用策略服务和本地可接入策略包。</p></div><div class="form-actions"><button class="button secondary" data-action="refresh-policy-catalog">重新扫描</button><button class="button" data-action="policy-onboarding">登记策略</button></div></div>
    <div class="workspace-grid"><section class="section"><div class="section-head"><div><h2>已登记策略</h2><p>调度器与策略接入层状态</p></div></div><div class="policy-list" data-slot="policies"></div></section>
    <section class="section"><div class="section-head"><div><h2>策略详情</h2><p data-slot="policy-detail-title">选择策略</p></div><span data-slot="policy-detail-state"></span></div><div class="section-body" data-slot="policy-detail"></div></section></div>
    <section class="section" style="margin-top:14px"><div class="section-head"><div><h2>可接入策略包</h2><p data-slot="catalog-status">正在扫描策略目录</p></div></div><div class="policy-list" data-slot="policy-catalog"></div></section>`;
  document.getElementById('view-batches').innerHTML = `
    <div class="page-head"><div><div class="eyebrow">Task Scheduling</div><h1>创建任务</h1><p>选择 Benchmark 及版本，再配置任务计划。</p></div><button class="button secondary" data-refresh>刷新批次</button></div>
    <div class="workspace-grid"><section class="section"><div class="section-head"><div><h2>创建评测批次</h2><p>先登记策略并确认可用，再提交任务计划。</p></div></div><div class="section-body">
      <form id="batch-form" class="batch-create-form"><div class="form-grid"><div class="field full"><label for="batch-name">批次名称</label><input id="batch-name" required maxlength="120" placeholder="例如 stack task validation"></div>
      <div class="field full"><label for="benchmark-select">Benchmark / 版本</label><select id="benchmark-select"><option value="robodojo/legacy">RoboDojo · legacy</option></select><small>仅列出可运行任务；调度到支持同一 Benchmark 和版本的工位。</small></div>
      <div class="field"><label for="task-scope">任务范围</label><select id="task-scope" name="task-scope"><option value="selected" selected>指定任务联调</option><option value="non-open-sample">全任务（每项共 N 次）</option><option value="non-open">34 个非 Open 任务（完整评测）</option><option value="development" hidden disabled>开发集</option><option value="paired" hidden disabled>双分支对照</option><option value="transfer" hidden disabled>迁移检查集</option><option value="all-tasks" hidden disabled>全部任务（每项 N 个布局）</option><option value="all-layouts" hidden disabled>全部任务（全部布局）</option></select></div>
      <div class="field"><label for="evaluation-seed">评测 Seed</label><select id="evaluation-seed" name="seed"><option value="0" selected>Seed 0</option><option value="1">Seed 1</option><option value="2">Seed 2</option></select></div>
      <div class="field"><label for="reserve">仿真 GPU 安全余量 (MiB)</label><input id="reserve" type="number" min="0" value="8192" required></div>
      <div class="field"><label for="batch-workstation-profile">GPU 工位配置</label><select id="batch-workstation-profile" aria-describedby="profile-scope"><option value="">沿用当前全局配置</option></select><small id="profile-scope">选定的配置在启动时对所有批次生效。</small></div></div>
      <details class="suite-guide" hidden><summary><span data-slot="suite-ready"></span><span data-slot="suite-count"></span></summary><div data-slot="suite-tasks"></div></details>
      <div class="task-builder"><div class="task-builder-head"><strong>任务计划</strong><span data-slot="task-plan-hint" aria-live="polite"></span></div>
      <div class="task-plan-settings hidden" id="sample-options">
        <label><span id="sample-count-label">每项总次数</span> <input id="sample-count" type="number" min="1" step="1" value="1" required disabled></label>
        <label id="random-sample-options"><input type="checkbox" id="include-random" checked> 标准版与 random 版分摊次数</label>
      </div>
      <div data-slot="task-rows"></div><button class="add-row" type="button" data-action="add-task">＋ 添加任务</button></div>
      <div class="form-actions"><button class="button" type="submit" data-submit-mode="create">创建批次</button></div></form>
    </div></section><div class="stack batch-control-stack"><section class="section batch-control"><div class="section-head"><div class="batch-control-title"><h2>批次详情与控制</h2><select class="batch-selector" data-slot="batch-selector" aria-label="选择已创建批次"></select></div></div><div class="section-body" data-slot="selected-batch"></div></section></div></div>`;
  document.getElementById('view-results').innerHTML = `
    <div class="page-head"><div><div class="eyebrow">Result Registry</div><h1>结果记录</h1><p>读取 RoboDojoGo 结果及 batch_results 历史记录，按运行 ID 关联视频。</p></div><div class="result-filter"><select data-filter="batch"><option value="">所有批次</option></select><select data-filter="result"><option value="">所有状态</option><option value="succeeded">成功</option><option value="failed">失败</option><option value="error">异常</option><option value="pending">待完成</option></select><button class="button danger" data-action="clear-records">清理记录</button></div></div>
    <section class="section results-list-view" data-slot="results-list-view"><div class="section-head"><div><h2>仿真结果</h2><p data-slot="result-count">加载中</p></div></div><div class="table-scroll"><table><thead><tr><th>运行 ID</th><th>任务</th><th>批次</th><th>策略</th><th>工位</th><th>结论</th><th>报告</th><th>视频</th><th>完成时间</th><th></th></tr></thead><tbody data-slot="results"></tbody></table></div><nav class="result-pagination" data-slot="result-pagination" aria-label="结果记录分页"></nav></section>
    `;
  document.getElementById('view-episodes').innerHTML = episodeShell();
  document.getElementById('view-settings').innerHTML = `
    <div class="page-head"><div><div class="eyebrow">Simulation Node</div><h1>节点状态</h1><p>节点心跳、资源池采样与工位运行状态。</p></div><button class="button secondary" data-refresh>检查节点</button></div>
    <div class="stack" data-slot="node-details"></div>`;
  document.querySelectorAll('.task-builder [data-slot="task-rows"]').forEach(slot => slot.innerHTML = taskRow());
  enableStationDragging(document.querySelector('[data-slot="station-details"]'));
  syncTaskPlanMode();
  document.querySelector('.content').style.visibility = 'visible';
}

function selectedBenchmark() {
  return {benchmark_id: state.benchmarkId || 'robodojo', benchmark_version: state.benchmarkVersion || 'legacy'};
}

function benchmarkLabel(value = {}) {
  return `${value.benchmark_id || 'robodojo'} / ${value.benchmark_version || 'legacy'}`;
}

function benchmarkTaskNames() {
  return [...new Set(Object.values(state.taskGroups || {}).flat())];
}

function taskScopeOptions() {
  const options = [{value: 'selected', label: '指定任务联调'}];
  if (selectedBenchmark().benchmark_id === 'robodojo') {
    return [...options, {value: 'non-open-sample', label: '全任务（每项共 N 次）'},
      {value: 'non-open', label: '34 个非 Open 任务（完整评测）'}];
  }
  const count = benchmarkTaskNames().length;
  const label = count ? `全部 ${count} 个任务` : '全部任务';
  if (state.taskSpecs?.length === count && count && state.taskSpecs.every(t => t.layout_sets)) {
    options.push({value: 'development', label: '开发集（全部开发布局）'});
    if (state.taskSpecs.some(t => t.paired)) options.push({value: 'paired', label: '双分支对照（仅开发集）'});
    options.push({value: 'transfer', label: '迁移检查集（留出布局）'});
  }
  return [...options, {value: 'all-tasks', label: `${label}（每项 N 个布局）`},
    {value: 'all-layouts', label: `${label}（全部布局）`}];
}

function syncTaskPlanMode() {
  const form = document.getElementById('batch-form');
  if (!form) return;
  const scopeSelect = form.querySelector('[name="task-scope"]');
  const benchmark = selectedBenchmark();
  const legacy = benchmark.benchmark_id === 'robodojo';
  const benchmarkKey = benchmarkLabel(benchmark);
  const sampleCount = form.querySelector('#sample-count');
  state.taskPlanCounts ||= {};
  if (state.taskPlanBenchmark && state.taskPlanBenchmark !== benchmarkKey) {
    state.taskPlanCounts[state.taskPlanBenchmark] = sampleCount.value;
    sampleCount.value = state.taskPlanCounts[benchmarkKey] ?? '1';
  }
  state.taskPlanBenchmark = benchmarkKey;
  const allowed = new Map(taskScopeOptions().map(option => [option.value, option.label]));
  [...scopeSelect.options].forEach(option => {
    option.disabled = !allowed.has(option.value);
    option.hidden = option.disabled;
    if (!option.disabled) option.textContent = allowed.get(option.value);
  });
  if (!allowed.has(scopeSelect.value)) scopeSelect.value = 'selected';
  const scope = scopeSelect.value;
  const selected = scope === 'selected';
  const sample = scope === 'non-open-sample' || scope === 'all-tasks';
  form.querySelector('#sample-options').classList.toggle('hidden', !sample);
  sampleCount.disabled = !sample;
  form.querySelector('#sample-count-label').textContent = legacy ? '每项总次数' : '每项布局数';
  form.querySelector('#random-sample-options').classList.toggle('hidden', !legacy);
  form.querySelector('#include-random').disabled = !legacy || !sample;
  form.querySelector('[data-slot="task-rows"]').classList.toggle('hidden', !selected);
  form.querySelector('[data-action="add-task"]')?.classList.toggle('hidden', !selected);
  form.querySelectorAll('[data-slot="task-rows"] input, [data-slot="task-rows"] select').forEach(input => {
    input.disabled = !selected;
  });
  const hint = form.querySelector('[data-slot="task-plan-hint"]');
  if (selected) {
    hint.textContent = '为所选 Seed 选择布局编号或取前 N 个布局';
    form.querySelectorAll('.task-item').forEach(updateTaskLayouts);
  } else if (sample || scope === 'all-layouts' || ['development', 'paired', 'transfer'].includes(scope)) {
    if (!state.taskCatalogLoaded) {
      hint.textContent = '正在加载任务和布局…';
      return;
    }
    const seed = Number(form.querySelector('#evaluation-seed').value);
    try {
      const count = sample ? form.querySelector('#sample-count').valueAsNumber : null;
      const includeRandom = form.querySelector('#include-random').checked;
      const plan = buildScopeLayoutPlan(scope, seed, count, includeRandom);
      if (legacy) {
        const {standard, random} = pairedLayoutCounts(count);
        const split = includeRandom ? `配对任务标准 ${standard} 次、random ${random} 次` : '配对任务仅跑标准版';
        hint.textContent = `Seed ${seed} · ${plan.length / count} 个非 Open 任务，每项 ${count} 次，${split}，共 ${plan.length} 次`;
      } else {
        const split = {development: '仅开发布局', paired: '每个场景各测两个分支', transfer: '留出布局，建议仅用于迁移检查'};
        let selection = sample ? `每项取前 ${count} 个布局` : split[scope] || '包含此 Seed 的全部已登记布局';
        if (['all-layouts', 'all-tasks'].includes(scope) && plan.some(item =>
          state.taskSpecs?.find(t => t.task_id === item.task_name)?.layout_sets?.transfer.includes(item.layout_id))) {
          selection += '（含留出布局）';
        }
        hint.textContent = `Seed ${seed} · ${new Set(plan.map(v => v.task_name)).size} 个任务，${selection}，共 ${plan.length} 次`;
      }
    } catch (error) {
      hint.textContent = error.message;
    }
  } else {
    hint.textContent = '34 个非 Open 任务，共 1700 个布局，Generalization 标准与 random 各取 25 个';
  }
}

function catalogOptions(selected) {
  const specs = new Map((state.taskSpecs || []).map(t => [t.task_id, t]));
  return Object.entries(state.taskGroups).map(([group, tasks]) => {
    const options = tasks.map(id => {
      const task = specs.get(id);
      const label = task?.name && task.name !== id ? `${task.name} · ${id}` : id;
      return `<option value="${escapeHtml(id)}" ${id === selected ? 'selected' : ''}>${escapeHtml(label)}</option>`;
    }).join('');
    return `<optgroup label="${escapeHtml(taskGroupLabels[group] || group)} · ${tasks.length}">${options}</optgroup>`;
  }).join('');
}

function taskRow(task = {}) {
  const taskOptions = catalogOptions(task.task_name);
  return `<div class="task-item">
    <div class="task-fields">
    <select name="task_name" required aria-label="任务组与任务">${taskOptions || '<option value="">加载任务目录…</option>'}</select>
    <label class="task-layout-field"><span>布局（可选）</span><input name="layout_ids" placeholder="如 0–4 或 0,2,4" aria-label="布局编号" value="${escapeHtml(String(task.layout_id ?? ''))}"></label>
    <label class="task-count-field"><span>布局数</span><input name="layout_count" type="number" min="1" max="10000" value="1" required aria-label="布局数"></label>
    </div><div class="task-row-actions"><div class="layout-summary" aria-live="polite"></div><button class="button quiet" type="button" data-action="remove-task" aria-label="移除此任务">移除</button></div></div>`;
}

function taskLayoutSelection(row) {
  const task = row.querySelector('[name="task_name"]').value;
  const seeds = [Number(document.getElementById('evaluation-seed').value)];
  return {task, seeds, catalog: state.layoutCatalog?.[task],
    text: row.querySelector('[name="layout_ids"]').value.trim(),
    count: row.querySelector('[name="layout_count"]').valueAsNumber};
}

function buildLayoutPlan({task, seeds, catalog, text, count}) {
  if (!catalog) throw new Error('此任务的布局目录尚未加载');
  const explicit = parseLayoutIds(text);
  if (!explicit.length && (!Number.isSafeInteger(count) || count < 1)) throw new Error('每 Seed 布局数须为正整数');
  const plans = [];
  for (const seed of seeds) {
    if (!Number.isInteger(seed) || seed < 0 || seed > 2) throw new Error('请选择 Seed 0、1 或 2');
    const available = catalog[seed] || [];
    if (!explicit.length && count > available.length) throw new Error(`Seed ${seed} 只有 ${available.length} 个布局，请调小数量`);
    const ids = explicit.length ? explicit : [...available].sort((a, b) => a - b).slice(0, count);
    const missing = explicit.filter(id => !available.includes(id));
    if (missing.length) throw new Error(`Seed ${seed} 没有布局 ${missing.join(', ')}`);
    for (const layout_id of ids) plans.push({task_name: task, seed, layout_id, repeat_count: 1});
  }
  return plans;
}

function pairedLayoutCounts(total) {
  const standard = Math.floor(total / 2);
  return {standard, random: total - standard};
}

function buildNonOpenLayoutPlan(seed, sampleCount = null, includeRandom = true) {
  if (!Number.isInteger(seed) || seed < 0 || seed > 2) throw new Error('请选择可用的评测 Seed');
  const count = sampleCount ?? 50;
  if (!Number.isSafeInteger(count) || count < 1) throw new Error('每项总次数须为正整数');
  const otherTasks = Object.entries(state.taskGroups)
    .filter(([group]) => ['memory', 'precision', 'long-horizon'].includes(group))
    .flatMap(([, names]) => names);
  const tasks = new Set([...otherTasks, ...(state.taskGroups.generalization || [])]);
  const suffix = '_random';
  const families = [...tasks].filter(task => !task.endsWith(suffix) || !tasks.has(task.slice(0, -suffix.length)));
  if (families.length !== 34 || (sampleCount === null && tasks.size !== 46)) {
    throw new Error('任务目录与 34 个非 Open 评测集不匹配');
  }
  const plans = [];
  function addLayouts(task, count) {
    if (count > 0) {
      plans.push(...buildLayoutPlan({task, seeds: [seed], catalog: state.layoutCatalog?.[task], text: '', count}));
    }
  }
  const {standard, random} = pairedLayoutCounts(count);
  for (const task of families) {
    const variant = task + suffix;
    if ((sampleCount === null || includeRandom) && tasks.has(variant)) {
      addLayouts(task, standard);
      addLayouts(variant, random);
    } else {
      addLayouts(task, count);
    }
  }
  return plans;
}

function buildBenchmarkLayoutPlan(seed, count = null) {
  if (!Number.isInteger(seed) || seed < 0 || seed > 2) throw new Error('请选择可用的评测 Seed');
  const tasks = benchmarkTaskNames();
  if (!tasks.length) throw new Error('当前 Benchmark 没有可运行任务');
  if (count !== null && (!Number.isSafeInteger(count) || count < 1)) throw new Error('每项布局数须为正整数');
  const plans = [];
  for (const task of tasks) {
    const catalog = state.layoutCatalog?.[task];
    try {
      const size = count ?? catalog?.[seed]?.length;
      plans.push(...buildLayoutPlan({task, seeds: [seed], catalog, text: '', count: size}));
      if (plans.length > 10000) throw new Error('任务总数上限为 10000');
    } catch (error) {
      throw new Error(`${task}：${error.message}`);
    }
  }
  return plans;
}

function buildScopeLayoutPlan(scope, seed, count = null, includeRandom = true) {
  if (!taskScopeOptions().some(option => option.value === scope) || scope === 'selected') {
    throw new Error('所选任务范围不适用于当前 Benchmark');
  }
  if (scope === 'all-tasks' && (!Number.isSafeInteger(count) || count < 1)) {
    throw new Error('每项布局数须为正整数');
  }
  if (['development', 'paired', 'transfer'].includes(scope)) {
    const plans = [];
    for (const task of benchmarkTaskNames()) {
      const spec = state.taskSpecs.find(row => row.task_id === task);
      if (scope === 'paired' && !spec?.paired) continue;
      const ids = spec?.layout_sets?.[scope === 'transfer' ? 'transfer' : 'development'];
      if (!ids?.length) throw new Error(`${task} 未登记所选布局集`);
      plans.push(...buildLayoutPlan({task, seeds: [seed], catalog: state.layoutCatalog[task], text: ids.join(','), count: 1}));
    }
    if (!plans.length || plans.length > 10000) throw new Error('请选择 1 至 10000 次任务');
    return plans;
  }
  return scope === 'all-tasks' || scope === 'all-layouts'
    ? buildBenchmarkLayoutPlan(seed, scope === 'all-tasks' ? count : null)
    : buildNonOpenLayoutPlan(seed, scope === 'non-open-sample' ? count : null, includeRandom);
}

function updateTaskLayouts(row) {
  const input = row.querySelector('[name="layout_count"]');
  const explicit = Boolean(row.querySelector('[name="layout_ids"]').value.trim());
  if (explicit && !input.readOnly) input.dataset.firstCount = input.value;
  if (!explicit && input.readOnly) input.value = input.dataset.firstCount ?? '1';
  input.readOnly = explicit;
  input.disabled = explicit;
  if (explicit) input.value = '';
  const selection = taskLayoutSelection(row);
  const available = selection.seeds.filter(Number.isInteger).map(seed =>
    `Seed ${seed} 可用 ${selection.catalog?.[seed]?.length || 0} 个`).join(' · ');
  const summary = row.querySelector('.layout-summary');
  const spec = state.taskSpecs?.find(t => t.task_id === selection.task);
  let message;
  try {
    const plan = buildLayoutPlan(selection);
    const perSeed = plan.length / selection.seeds.length;
    if (explicit) input.value = perSeed;
    message = `Seed ${selection.seeds[0]} ${explicit ? '已选' : '取前'} ${perSeed} 个布局，共 ${plan.length} 次`;
    if (spec?.layout_sets && plan.some(item => spec.layout_sets.transfer.includes(item.layout_id))) message += '（含留出布局）';
  } catch (error) { message = error.message; }
  summary.textContent = [selection.catalog && available, message].filter(Boolean).join(' ｜ ');
  if (spec?.layout_sets) {
    const {development, transfer} = spec.layout_sets;
    const tip = spec.paired ? '相邻偶数和奇数为一组对照。' : '';
    const detail = document.createElement('div');
    detail.textContent = `${spec.description} 上限 ${spec.step_limit} 步。${tip}开发 ${development.join('、')}，留出 ${transfer.join('、')}。`;
    summary.appendChild(detail);
  }
}

function batchesOfState(...states) { return state.batches.filter(batch => states.includes(batch.state)); }
function allItems() { return state.batches.flatMap(batch => (batch.items || []).map(item => ({...item, batch_name: batch.name, batch_state: batch.state}))); }
function itemTerminal(item) { return ['succeeded', 'failed', 'exception', 'interrupted'].includes(item.state); }
function completedCount(batch) { return (batch.items || []).filter(itemTerminal).length; }
function canRetryItem(item, batch) {
  return ['failed', 'exception'].includes(item.state) &&
    ['completed', 'failed', 'queued', 'running', 'stopped'].includes(batch.state) &&
    Number(item.attempt_number || 0) < MAX_ITEM_ATTEMPT_COUNT;
}
function itemFailureHint(item) {
  const error = item.last_error || item.result?.error;
  const detail = typeof error === 'string' ? error : error?.message || error?.code;
  if (!detail && item.retry_pending) return '资源故障后等待人工恢复批次';
  if (!detail) return '';
  return `${detail}${item.retry_pending ? '；等待人工恢复后重试' : ''}`;
}
function itemVerdict(item) {
  if (item.state === 'exception') return 'error';
  if (item.state === 'interrupted') return 'error';
  if (item.state === 'failed' && isRuntimeException(item.result)) return 'error';
  return item.state === 'scene_ready' ? 'preparing' : item.state;
}
const gradeNumber = new Intl.NumberFormat('zh-CN', {maximumFractionDigits: 2});
function taskGrades(items) {
  let successes = 0, judged = 0, scored = 0, points = 0;
  for (const item of items) {
    const verdict = itemVerdict(item);
    if (verdict !== 'succeeded' && verdict !== 'failed') continue;
    judged++;
    if (verdict === 'succeeded') successes++;
    const score = item.result?.score;
    if (Number.isFinite(score) && score >= 0 && score <= 1) {
      scored++;
      points += 100 * score;
    }
  }
  return {successes, judged, scored, points,
    rate: judged ? gradeNumber.format(100 * successes / judged) + '%' : '—',
    average: scored ? gradeNumber.format(points / scored) : '—'};
}
function taskGroupStatus(items, batch) {
  const active = items.some(item => activeEpisodeStates.has(item.state));
  if (active && batch?.state === 'stopping') return 'stopping';
  if (items.some(item => item.state === 'running')) return 'running';
  if (items.some(item => ['preparing', 'scene_ready'].includes(item.state))) return 'preparing';
  if (items.some(item => item.state === 'assigned')) return 'assigned';
  if (items.some(item => itemVerdict(item) === 'error' && item.state !== 'interrupted')) return 'error';
  if (items.some(item => item.state === 'interrupted')) return 'interrupted';
  if (items.some(item => itemVerdict(item) === 'failed')) return 'failed';
  if (items.length && items.every(item => item.state === 'succeeded')) return 'completed';
  if (items.some(item => item.state === 'queued')) {
    return ['stopping', 'stopped', 'paused', 'cancelled'].includes(batch?.state) ? batch.state : 'queued';
  }
  for (const status of ['paused', 'stopped', 'cancelled']) {
    if (items.some(item => item.state === status)) return status;
  }
  return 'unknown';
}
function isRuntimeException(result) {
  if (result?.state === 'exception') return true;
  if (!result || result.success !== false) return false;
  if (result.source === 'robodojo_runtime') return true;
  return Boolean(result.error?.code && result.error.code !== 'policy_ended_before_task_success');
}
function resultVerdict(result, pending = 'unknown') {
  if (result?.success === true) return 'succeeded';
  if (result?.success !== false) return pending;
  const error = result.error;
  if (error?.type === 'provider_error' &&
      ['not_enough_balance', 'insufficient_quota', 'billing_hard_limit_reached'].includes(String(error.code).toLowerCase())) return 'model_quota';
  return isRuntimeException(result) ? 'error' : 'failed';
}
function itemStatus(item, batch) {
  if (batch?.state === 'stopping' && !['queued', 'succeeded', 'failed', 'exception', 'stopped', 'interrupted', 'cancelled'].includes(item.state)) {
    return '<span class="status-text running">停止中</span>';
  }
  if (item.state === 'stopped') return '<span class="status-text paused">已停止</span>';
  const hint = itemFailureHint(item);
  const verdict = ['failed', 'exception'].includes(item.state) && resultVerdict(item.result) === 'model_quota'
    ? 'model_quota' : itemVerdict(item);
  if (hint) return `<span class="status-text ${stateClass(verdict)}" title="${escapeHtml(hint)}" aria-label="${escapeHtml(stateText(verdict))}：${escapeHtml(hint)}">${escapeHtml(stateText(verdict))}</span>`;
  return tag(verdict);
}
function workstationLabel(item) {
  if (!item.workstation_id) return '待分配';
  const stationNumber = item.workstation_id.match(/-ws-(\d+)$/)?.[1];
  const gpuIndex = `${item.resource_pool_id || ''} ${item.workstation_id}`.match(/-gpu-(\d+)(?:\s|$|-ws-)/)?.[1];
  const station = stationNumber ? `工位 ${stationNumber.padStart(3, '0')}` : item.workstation_id;
  return gpuIndex ? `GPU ${gpuIndex} · ${station}` : station;
}
function selectedBatch() { return state.batches.find(batch => batch.batch_id === state.selectedBatchId) || state.batches[0] || null; }
function batchRunStatus(batch) {
  if (!batch) return 'not_started';
  if (!state.batchDataFresh) return 'unknown';
  if (batch.state === 'stopping') return 'stopping';
  return state.batchStatuses[batch.batch_id]?.status || (
    ['queued', 'running', 'stopping'].includes(batch.state) ? 'running' :
      batch.state === 'completed' ? 'completed' :
        ['stopped', 'paused', 'cancelled'].includes(batch.state) ? 'stopped' : 'not_started'
  );
}
function latestFirst(a, b) { return String(b.updated_at || b.created_at || '').localeCompare(String(a.updated_at || a.created_at || '')); }

async function syncBatchDetail(batchId) {
  const detail = await api(`/batches/${encodeURIComponent(batchId)}`);
  const index = state.batches.findIndex(batch => batch.batch_id === batchId);
  if (index >= 0) state.batches[index] = detail;
  else state.batches.unshift(detail);
  state.selectedBatchId = batchId;
  state.batchDataFresh = true;
  state.batchDataError = '';
  const status = await api(`/batches/${encodeURIComponent(batchId)}/status`).catch(() => null);
  state.batchStatuses = status ? {[batchId]: status} : {};
  renderMetrics();
  renderBatches();
  return detail;
}

function batchActionConfirmed(batch, action) {
  if (['start', 'resume', 'restart'].includes(action)) return ['queued', 'running'].includes(batch.state);
  if (action === 'stop') return ['stopping', 'stopped', 'paused', 'cancelled', 'completed'].includes(batch.state);
  return false;
}

function poolStepper(size, poolId, label) {
  const locked = savingPoolSize || (!poolId && state.batches.some(batch => ['queued', 'running', 'stopping'].includes(batch.state)));
  const reset = state.workstationPool.overridden_pools?.includes(poolId)
    ? `<button class="text-link" data-pool-adjust="default" aria-label="${escapeHtml(label)}恢复默认" ${locked ? 'disabled' : ''}>恢复默认</button>` : '';
  return `<div class="pool-stepper" data-pool-id="${escapeHtml(poolId)}">
    <button class="icon-btn" data-pool-adjust="-1" aria-label="减少${escapeHtml(label)}" ${locked || size <= (poolId ? 0 : 1) ? 'disabled' : ''}>−</button>
    <output>${Number(size)}</output>
    <button class="icon-btn" data-pool-adjust="1" aria-label="增加${escapeHtml(label)}" ${locked || size >= 30 ? 'disabled' : ''}>+</button>${reset}</div>`;
}

function renderMetrics() {
  const nodes = state.nodes;
  const onlineNodes = nodes.filter(node => ['online', 'degraded'].includes(node.state)).length;
  const current = selectedBatch();
  const summary = state.batchMetrics[current?.batch_id] || {};
  const usage = summary.live_usage || summary;
  const usageScope = summary.live_usage ? `已记录 ${usage.episode_count} 局 · 含运行中` : '已结束且有用量的局';
  const costFoot = usage.cost_available ? `${usageScope} · 官方标准费率估算`
    : usage.episode_count ? '部分模型缺少费率' : '等待用量或模型费率';
  const itemCounts = current?.item_counts || {};
  const finishedItems = (itemCounts.succeeded || 0) + (itemCounts.failed || 0) + (itemCounts.exception || 0);
  const successRate = Array.isArray(current?.items) ? taskGrades(current.items).rate : '—';
  const activeItems = Object.entries(itemCounts).reduce((count, [status, value]) =>
    count + (['assigned', 'preparing', 'scene_ready', 'running', 'stopping'].includes(status) ? Number(value || 0) : 0), 0);
  const averageSimulation = summary.average_simulation_seconds != null
    ? fmtDuration(summary.average_simulation_seconds)
    : current && activeItems > 0 ? '运行中' : '暂无数据';
  const simulationFoot = current && activeItems > 0
    ? `已结束 ${finishedItems} 个 · 运行完成后统计`
    : current ? `已结束 ${finishedItems} 个 · 成功率 ${successRate}` : '选择批次后显示';
  const metrics = [
    ['平均仿真耗时', averageSimulation, simulationFoot],
    ['平均推理耗时', fmtDuration(summary.average_inference_seconds), '每 episode 模型请求耗时总和的平均值'],
    ['平均 Token 输入量', fmtTokens(usage.input_tokens), usageScope],
    ['平均推理成本', fmtCost(usage.estimated_cost_usd), costFoot],
    ['总推理成本', fmtCost(usage.total_estimated_cost_usd), costFoot],
  ];
  document.querySelector('[data-slot="metrics"]').innerHTML = metrics.map(([label, value, foot]) => `<div class="metric"><div class="metric-label">${label}</div><div class="metric-value">${value}</div><div class="metric-foot">${escapeHtml(foot)}</div></div>`).join('');
  const policyGpuSamples = state.policyGpuResources.filter(gpu => gpu.memory_total_mib != null);
  const policyUsed = policyGpuSamples.length
    ? policyGpuSamples.reduce((sum, gpu) => sum + Number(gpu.memory_used_mib || 0), 0) : null;
  const policyTotal = policyGpuSamples.length
    ? policyGpuSamples.reduce((sum, gpu) => sum + Number(gpu.memory_total_mib || 0), 0) : null;
  const defaultControl = document.querySelector('[data-slot="default-pool-size"]');
  if (defaultControl) defaultControl.innerHTML = poolStepper(state.workstationPool.configured, '', '默认工位');
  renderWorkstationProfiles();
  document.querySelector('[data-slot="policy-memory"]').textContent = policyUsed == null
    ? (state.policyGpuError ? '不可用' : '暂无占用') : `${fmtMib(policyUsed)} / ${fmtMib(policyTotal)}`;
  document.querySelector('[data-slot="policy-memory-bar"]').style.width =
    `${policyTotal ? Math.min(100, policyUsed * 100 / policyTotal) : 0}%`;
  const indicator = document.querySelector('.node-indicator');
  if (indicator) {
    indicator.innerHTML = `<span class="dot" style="background:${onlineNodes ? 'var(--green)' : 'var(--red)'}"></span> ${onlineNodes} 个节点在线`;
  }
}

function renderWorkstationProfiles() {
  const {profiles = [], active_profile} = state.workstationPool;
  const select = document.getElementById('batch-workstation-profile');
  const existing = Array.from(select.options).slice(1);
  if (existing.length !== profiles.length || existing.some((option, i) => option.value !== profiles[i])) {
    const previous = select.value;
    select.replaceChildren(new Option('沿用当前全局配置', ''), ...profiles.map(name => new Option(name, name)));
    select.value = profiles.includes(previous) ? previous : '';
  }
  const form = document.getElementById('save-workstation-profile');
  const button = form.querySelector('button');
  button.disabled = savingPoolSize || !Object.keys(state.workstationPool.pool_sizes || {}).length;
  button.textContent = profiles.includes(form.elements.profile_name.value.trim()) ? '更新配置' : '保存配置';
  document.querySelector('[data-slot="active-workstation-profile"]').textContent =
    active_profile ? `当前全局配置 · ${active_profile}` : '当前全局配置 · 自定义';
}

function enableStationDragging(container) {
  let startX, startScroll;
  container.addEventListener('pointerdown', event => {
    if (event.button !== 0 || event.pointerType !== 'mouse') return;
    startX = event.clientX;
    startScroll = container.scrollLeft;
    container.setPointerCapture(event.pointerId);
  });
  container.addEventListener('pointermove', event => {
    if (startX == null) return;
    const delta = event.clientX - startX;
    if (Math.abs(delta) > 3) container.classList.add('dragging');
    container.scrollLeft = startScroll - delta;
  });
  container.addEventListener('lostpointercapture', () => {
    startX = null;
    container.classList.remove('dragging');
  });
}

function customMemorySummary(node) {
  const ram = node.metadata?.runtime?.custom_memory;
  if (!ram?.max_active) return '';
  const low = ram.available_mib == null || ram.available_mib < ram.reserve_mib + ram.pending_mib + ram.per_worker_mib;
  const stale = node.state !== 'online';
  return `<div class="meta" style="margin-top:12px">
    <label>${escapeHtml(node.node_id)} · 主机内存${stale ? '（最近上报）' : ''}</label>
    <strong>可用 ${fmtMib(ram.available_mib)} / ${fmtMib(node.metadata.host?.memory_total_mib)}
    · 安全余量 ${fmtMib(ram.reserve_mib)} · 启动预留 ${fmtMib(ram.pending_mib)}
    ${low ? '<span class="status-text failed"> · 暂停新增工位</span>' : ''}</strong>
    <div>自建仿真 · ${ram.shared ? '每卡共享' : '每局独立'} · 已准入 ${Object.keys(ram.active || {}).length} / ${Number(ram.max_active)}
    · 每卡最多 ${Number(ram.max_per_gpu)} 个 · 单工位预算 ${fmtMib(ram.per_worker_mib)}
    · 节点等待准入 ${Number(ram.waiting)}</div></div>`;
}

function containerMemory(sample, label) {
  return sample ? `<div class="meta" title="容器内存含文件缓存，峰值按容器统计"><label>${label} · 当前 / 峰值</label><strong>${fmtMib(sample.current_mib)} / ${fmtMib(sample.peak_mib)}</strong></div>` : '';
}

function renderProcesses() {
  const hostMemory = document.querySelector('[data-slot="custom-memory"]');
  if (hostMemory) hostMemory.innerHTML = state.nodes.map(customMemorySummary).join('');
  const cards = [];
  const stationCards = [];
  const counts = {idle: 0, occupied: 0, error: 0, unregistered: 0};
  const itemByExecution = new Map(allItems().filter(item => item.execution_id).map(item => [item.execution_id, item]));
  const batchNames = new Map(state.batches.map(batch => [batch.batch_id, batch.name]));
  const now = Date.now();
  for (const node of state.nodes) {
    const runtime = node.metadata?.runtime || {};
    const pools = [...(node.resource_pools || [])].sort((a, b) =>
      a.resource_pool_id.localeCompare(b.resource_pool_id, undefined, {numeric: true}));
    for (const pool of pools) {
      const poolId = pool.resource_pool_id;
      const gpuIndex = poolId.match(/-gpu-(.+)$/)?.[1]
        ?? node.metadata?.gpu_samples?.find(sample => sample.gpu_id === pool.gpu_id)?.gpu_index;
      const gpuLabel = gpuIndex == null ? (pool.gpu_id || 'GPU') : `GPU ${gpuIndex}`;
      const label = state.nodes.length > 1 ? `${node.node_id} · ${gpuLabel}` : gpuLabel;
      const capacity = state.workstationPool.pool_sizes?.[poolId];
      const poolStations = (node.workstations || []).filter(station => station.resource_pool_id === poolId);
      const stations = capacity != null && Array.isArray(state.workstationPool.slots)
        ? state.workstationPool.slots.filter(slot => slot.resource_pool_id === poolId)
        : poolStations;
      let occupied = 0;
      let hasError = false;
      for (const station of stations) {
        const executionId = station.current_execution_id || station.execution_id || station.assignment?.execution_id;
        const ram = runtime.custom_memory;
        const worker = ram?.active?.[executionId];
        const memoryHtml = worker && !ram.shared ? containerMemory(ram.containers?.[worker.container], '工位内存') : '';
        const busy = Boolean(executionId || ACTIVE_WORKSTATION_STATES.has(station.state) || station.status === 'busy');
        const error = station.status === 'error' || ['error', 'unhealthy'].includes(station.state);
        const status = station.registered === false ? 'unregistered' : error ? 'error' : busy ? 'occupied' : 'idle';
        counts[status]++;
        if (busy) occupied++;
        if (error) hasError = true;
        const item = itemByExecution.get(executionId);
        const elapsed = item?.started_at ? Math.max(0, Math.floor((now - new Date(item.started_at)) / 1000)) : null;
        const elapsedText = elapsed == null ? '—' : `${String(Math.floor(elapsed / 60)).padStart(2, '0')}:${String(elapsed % 60).padStart(2, '0')}`;
        const number = String(station.index ?? station.workstation_id?.match(/-ws-(\d+)$/)?.[1] ?? 1).padStart(3, '0');
        const policy = item?.policy_id || station.assignment?.policy_id;
        const batch = item?.batch_name || batchNames.get(station.assignment?.batch_id) || station.assignment?.batch_id;
        stationCards.push(`<article class="station" title="${escapeHtml(station.availability_reason || node.node_id)}"><div class="station-top"><strong>${escapeHtml(label)} · 工位 ${escapeHtml(number)}</strong>${tag(status)}</div>
          <div class="station-info"><div>任务<b>${escapeHtml(item?.task_name || '—')}</b></div><div>策略服务<b>${escapeHtml(policy || '—')}</b></div>
          <div>批次<b>${escapeHtml(batch || '—')}</b></div><div>运行时长<b>${elapsedText}</b></div></div>${memoryHtml}</article>`);
      }
      const processes = (runtime.processes || []).filter(process => String(process.gpu_index) === String(gpuIndex)
        || poolStations.some(station => station.process_id && station.process_id === process.process_id));
      const failed = node.state === 'offline' || hasError || processes.some(process => process.state === 'error')
        || (capacity !== 0 && (processes.some(process => !['ready', 'running'].includes(process.state))
          || (runtime.ready === false && !processes.length)));
      let status = failed ? 'error' : occupied ? 'running' : 'idle';
      let statusText = failed ? '异常' : occupied ? '忙碌' : '空闲';
      if (capacity === 0 && !failed) {
        status = occupied ? 'running' : 'off';
        statusText = occupied ? '等待工位释放' : processes.some(process => process.state === 'stopping') ? '容器停止中' : '已停用';
      }
      const total = pool.memory_total_mib;
      const used = pool.memory_used_mib ?? (total != null && pool.memory_free_mib != null ? Math.max(0, total - pool.memory_free_mib) : null);
      const memory = used == null || total == null ? '暂无采样' : `${fmtMib(used)} / ${fmtMib(total)}`;
      const percent = total && used != null ? Math.min(100, used * 100 / total) : 0;
      const capacityControl = capacity == null ? '等待工位配置' : poolStepper(capacity, poolId, `${label} 的并发工位`);
      cards.push(`<article class="gpu-config-card" data-gpu-pool="${escapeHtml(poolId)}"><div class="gpu-card-head"><strong title="${escapeHtml(node.node_id)}">${escapeHtml(label)}</strong><span class="state ${status}">${statusText}</span></div>
        <div class="meta"><label>仿真显存</label><strong>${escapeHtml(memory)}</strong><div class="memory"><i style="width:${percent.toFixed(1)}%"></i></div></div>
        ${runtime.custom_memory?.shared ? containerMemory(Object.values(runtime.custom_memory.containers || {}).find(row => String(row.gpu_index) === String(gpuIndex)), '共享容器内存') : ''}
        <div class="meta"><label>并发工位上限</label>${capacityControl}</div></article>`);
    }
  }
  document.querySelector('[data-slot="station-counts"]').innerHTML =
    `<span class="station-count idle">${counts.idle} 空闲</span><span class="station-count busy">${counts.occupied} 忙碌</span><span class="station-count error">${counts.error} 异常</span>`
    + (counts.unregistered ? `<span class="station-count">${counts.unregistered} 待注册</span>` : '');
  document.querySelector('[data-slot="station-details"]').innerHTML = stationCards.join('') || '<div class="empty">暂无工位</div>';
  const grid = document.querySelector('[data-slot="processes"]');
  const markup = cards.join('') || '<div class="empty">暂无仿真节点资源</div>';
  // Keep keyboard focus on the capacity controls across polling updates.
  if (renderedGpuCards !== markup) {
    grid.innerHTML = markup;
    renderedGpuCards = markup;
  }
}

function renderPolicyLists() {
  const list = state.policies;
  const itemHtml = policy => `<div class="policy-row"><div class="policy-name"><span class="policy-icon">${escapeHtml((policy.policy_name || policy.policy_id || '?').slice(0, 2).toUpperCase())}</span><div><strong>${escapeHtml(policy.policy_name || policy.policy_id)}</strong><small>${escapeHtml(policy.policy_id)} · 调度 ${escapeHtml(stateText(policy.scheduler_state))} · 接入层 ${policy.access_registered ? '已登记' : '未登记'}</small></div></div></div>`;
  const summary = document.querySelector('[data-slot="policy-summary"]');
  const pageList = document.querySelector('[data-slot="policies"]');
  const checkedPackages = new Map(state.policyCatalog.map(candidate => [candidate.policy_id, candidate]));
  const availablePolicies = list.filter(policy => {
    const checked = checkedPackages.get(policy.policy_id);
    return policyReady(policy) && checked?.available === true;
  });
  if (summary) summary.innerHTML = availablePolicies.length ? availablePolicies.slice(0, 6).map(policy => {
    const checked = checkedPackages.get(policy.policy_id);
    return `<div class="policy-row"><div class="policy-name"><span class="policy-icon">${escapeHtml((policy.policy_name || policy.policy_id || '?').slice(0, 2).toUpperCase())}</span><div><strong>${escapeHtml(policy.policy_name || policy.policy_id)}</strong><small>上一次检查：${escapeHtml(fmtTime(checked.checked_at))}</small></div></div></div>`;
  }).join('') : '<div class="empty">暂无通过检查且环境就绪的策略服务</div>';
  pageList.innerHTML = list.length ? list.map(policy => `<div class="policy-row" role="button" tabindex="0" data-policy="${escapeHtml(policy.policy_id)}">${itemHtml(policy).replace(/^<div class="policy-row">|<\/div>$/g, '')}</div>`).join('') : '<div class="empty">暂无已登记策略</div>';
  const catalogSlot = document.querySelector('[data-slot="policy-catalog"]');
  if (catalogSlot) {
    catalogSlot.innerHTML = state.policyCatalog.length ? state.policyCatalog.map(candidate => {
      const registered = list.some(item => item.policy_id === candidate.policy_id && item.access_registered);
      return `<div class="policy-row"><div class="policy-name"><span class="policy-icon">${escapeHtml((candidate.policy_name || candidate.policy_id).slice(0, 2).toUpperCase())}</span><div><strong>${escapeHtml(candidate.policy_name || candidate.policy_id)}</strong><small>${candidate.available ? `校验通过 · ${escapeHtml((candidate.checks || []).join('、'))}` : `不可用 · ${escapeHtml(candidate.error || '校验失败')}`}</small></div></div><div class="form-actions"><button class="text-link" data-copy-policy-prompt="${escapeHtml(candidate.policy_id)}">复制接入说明</button><button class="button secondary" data-register-policy="${escapeHtml(candidate.policy_id)}" ${!candidate.available || registered ? 'disabled' : ''}>${registered ? '已登记' : '登记'}</button></div></div>`;
    }).join('') : '<div class="empty">策略目录中没有通过检查的 XPolicyLab 包。</div>';
    const status = document.querySelector('[data-slot="catalog-status"]');
    if (status) status.textContent = `扫描到 ${state.policyCatalog.length} 个策略包，其中 ${state.policyCatalog.filter(item => item.available).length} 个通过检查`;
  }
  // The run overview owns the batch concurrency cap. Package limits are
  // reported as live capacity and enforced by the policy access service.
  if (!list.some(policy => policy.policy_id === state.selectedPolicyId)) state.selectedPolicyId = list[0]?.policy_id || null;
  renderPolicyDetail();
}

async function refreshPolicyCatalog(force = false) {
  if (state.catalogLoading) return;
  if (!force && Date.now() - state.catalogAt < 20000) return;
  state.catalogLoading = true;
  const status = document.querySelector('[data-slot="catalog-status"]');
  if (status) status.textContent = '正在扫描策略目录并检查各策略运行环境';
  try {
    const result = await api(`/policy-catalog${force ? '?refresh=1' : ''}`);
    state.policyCatalog = result.packages || [];
    state.catalogAt = Date.now();
    renderPolicyLists();
  } catch (error) {
    if (status) status.textContent = `策略扫描失败：${error.message}`;
  } finally {
    state.catalogLoading = false;
  }
}

function changeBenchmark(key) {
  const current = selectedBenchmark();
  if (key === `${current.benchmark_id}/${current.benchmark_version}`) return;
  [state.benchmarkId, state.benchmarkVersion] = key.split('/');
  state.taskCatalogLoaded = false;
  state.taskGroups = {};
  state.layoutCatalog = {};
  state.taskSpecs = [];
  const select = document.getElementById('benchmark-select');
  if (![...select.options].some(option => option.value === key)) select.add(new Option(key, key));
  select.value = key;
  document.querySelector('[data-slot="task-rows"]').innerHTML = taskRow();
  document.querySelector('.suite-guide').hidden = true;
  syncTaskPlanMode();
}

function renderSuiteGuide() {
  const panel = document.querySelector('.suite-guide');
  if (!panel) return;
  const specs = state.taskSpecs || [];
  panel.hidden = !specs.length || !specs.every(task => task.layout_sets);
  if (panel.hidden) return;
  panel.querySelector('[data-slot="suite-count"]').textContent = `查看 ${specs.length} 项任务与步数`;
  panel.querySelector('[data-slot="suite-tasks"]').innerHTML = specs.map(task =>
    `<div class="suite-task"><strong>${escapeHtml(task.name)}</strong><span>${escapeHtml(task.description)}</span><small>${Number(task.step_limit)} 步</small></div>`
  ).join('');
  updateSuiteSupport();
}

function updateSuiteSupport() {
  const panel = document.querySelector('.suite-guide');
  if (!panel || panel.hidden) return;
  const key = selectedBenchmark();
  const counts = [];
  for (const node of state.nodes) {
    if (node.state !== 'online') continue;
    const stations = node.metadata?.runtime?.workstations || [];
    const supported = stations.filter(row => (row.benchmark_capabilities || []).some(cap =>
      cap.benchmark_id === key.benchmark_id && cap.benchmark_version === key.benchmark_version &&
      state.taskSpecs.every(t => cap.task_ids?.includes(t.task_id))));
    if (supported.length) counts.push(`${node.node_id} · ${supported.length} 个兼容工位`);
  }
  const status = panel.querySelector('[data-slot="suite-ready"]');
  status.textContent = counts.join(' ｜ ') || '等待节点上报兼容工位';
  status.classList.toggle('waiting', !counts.length);
}

async function refreshTaskCatalog() {
  if (state.taskCatalogLoaded) return;
  const request = (state.taskCatalogRequest || 0) + 1;
  state.taskCatalogRequest = request;
  const identity = selectedBenchmark();
  try {
    const [registry, result] = await Promise.all([
      api('/benchmarks'), api(`/tasks?${new URLSearchParams(identity)}`),
    ]);
    if (request !== state.taskCatalogRequest) return;
    if (result.benchmark_id !== identity.benchmark_id || result.benchmark_version !== identity.benchmark_version) {
      throw new Error('任务目录与所选 Benchmark 版本不一致');
    }
    state.benchmarks = registry.benchmarks || [];
    const benchmarkSelect = document.getElementById('benchmark-select');
    benchmarkSelect.innerHTML = state.benchmarks.map(item => `<option value="${escapeHtml(`${item.benchmark_id}/${item.benchmark_version}`)}">${escapeHtml(item.name)} · ${escapeHtml(item.benchmark_version)}（${Number(item.ready_task_count)} 个可运行任务）</option>`).join('');
    benchmarkSelect.value = `${identity.benchmark_id}/${identity.benchmark_version}`;
    state.taskGroups = result.groups || {};
    state.layoutCatalog = result.layouts || {};
    state.taskSpecs = result.task_specs || [];
    document.querySelectorAll('[data-slot="task-rows"] .task-item').forEach(row => {
      const select = row.querySelector('[name="task_name"]');
      const selected = select.value || 'stack_bowls';
      select.innerHTML = catalogOptions(selected);
      select.value = Object.values(state.taskGroups).some(tasks => tasks.includes(selected)) ? selected : (Object.values(state.taskGroups).flat()[0] || '');
    });
    state.taskCatalogLoaded = true;
    renderSuiteGuide();
    syncTaskPlanMode();
  } catch (error) {
    if (request === state.taskCatalogRequest) toast(`任务目录加载失败：${error.message}`, true);
  }
}

function renderPolicyDetail() {
  const policy = state.policies.find(item => item.policy_id === state.selectedPolicyId);
  document.querySelector('[data-slot="policy-detail-title"]').textContent = policy?.policy_name || '选择策略';
  document.querySelector('[data-slot="policy-detail-state"]').innerHTML = policy ? tag(policy.scheduler_state) : '';
  document.querySelector('[data-slot="policy-detail"]').innerHTML = policy ? `<div class="detail-kv">
    <div><span>策略 ID</span><strong>${escapeHtml(policy.policy_id)}</strong></div><div><span>调度状态</span><strong>${escapeHtml(stateText(policy.scheduler_state))}</strong></div>
    <div><span>接入层登记</span><strong>${policy.access_registered ? '已登记' : '未登记'}</strong></div><div><span>XPolicyLab 入口</span><strong>${escapeHtml(policy.entrypoint || '—')}</strong></div>
    <div><span>配置引用</span><strong>${escapeHtml(policy.config_ref || '—')}</strong></div><div><span>环境引用</span><strong>${escapeHtml(policy.environment_ref || '—')}</strong></div>
  </div>` : '<div class="empty">选择一项策略查看登记信息。</div>';
}

function policyPrompt(candidate) {
  const packageId = candidate?.policy_id || '策略包名';
  const packagePath = candidate?.package_path || `XPolicyLab/policy/${packageId}`;
  return `请阅读 RoboDojoGo 的策略服务接入方法，并把本地 XPolicyLab RoboDojo 策略包接入控制台。\n\n策略包：${packageId}\n目录：${packagePath}\n\n请保持 Agent 逻辑不变，补齐平台需要的包清单、独立运行环境和启动配置；完成后运行包校验，并确认策略服务可正常启动。不要改 RoboDojo 的 XPolicyLab 通信协议。`;
}

function showPolicyPrompt(candidate = state.policyCatalog.find(item => item.available)) {
  if (!candidate) { toast('当前没有扫描到可接入的策略包', true); return; }
  let dialog = document.getElementById('policy-onboarding-dialog');
  if (!dialog) {
    dialog = document.createElement('dialog');
    dialog.id = 'policy-onboarding-dialog';
    dialog.innerHTML = `<form method="dialog" class="section-body"><div class="section-head" style="padding:0 0 12px"><div><h2>策略接入说明</h2><p>复制给你的代码 Agent 完成策略包接入</p></div><button class="icon-btn" value="cancel" aria-label="关闭">×</button></div><textarea readonly rows="9" style="width:100%;background:#0f1a21;border:1px solid #34474e;border-radius:4px;color:var(--text);padding:10px;resize:vertical"></textarea><div class="form-actions" style="margin-top:12px"><button class="button" type="button" data-copy-prompt>复制 Markdown</button><button class="button secondary" value="cancel">关闭</button></div></form>`;
    document.body.append(dialog);
  }
  dialog.querySelector('textarea').value = policyPrompt(candidate);
  dialog.querySelector('[data-copy-prompt]').onclick = async () => {
    const textarea = dialog.querySelector('textarea');
    try { await navigator.clipboard.writeText(textarea.value); }
    catch { textarea.select(); document.execCommand('copy'); }
    toast('接入说明已复制');
  };
  dialog.showModal();
}

async function registerPolicyCandidate(policyId) {
  const candidate = state.policyCatalog.find(item => item.policy_id === policyId);
  if (!candidate?.available) throw new Error(candidate?.error || '策略包未通过检查');
  await post('/policies', {
    policy_id: candidate.policy_id,
    policy_name: candidate.policy_name,
    entrypoint: candidate.entrypoint,
    config_ref: `package:${candidate.policy_id}`,
    interface_name: candidate.interface_name,
    interface_version: candidate.interface_version,
  });
  state.selectedPolicyId = candidate.policy_id;
  toast(`策略 ${candidate.policy_id} 已登记；首次任务执行时会按需启动`);
  await refreshAll();
  await refreshPolicyCatalog(true);
}

// These values belong to the process that served the run. Never infer them from the current policy.
function policyVersion(code) {
  if (typeof code?.revision !== 'string' || !code.revision) return null;
  const commit = code.git_source_commit || code.git_commit;
  const summary = [String(commit || '').slice(0, 7), code.revision.slice(0, 10)].filter(Boolean).join(' · ');
  const detail = [
    code.git_source_commit && `策略提交 ${code.git_source_commit}`,
    code.git_commit && `启动时 HEAD ${code.git_commit}`,
    code.git_dirty && '策略目录有未提交的改动',
    `SHA-256 ${code.revision}`,
    Array.isArray(code.dependencies) && code.dependencies.length && `共享依赖 ${code.dependencies.join('、')}`,
  ].filter(Boolean).join('\n');
  return {summary: summary + (code.git_dirty ? ' *' : ''), detail};
}

function policyVersionLines(record) {
  const attempts = record.attempts?.some(row => row.policy_code) ? record.attempts : [record];
  return attempts.map(row => {
    const version = policyVersion(row.policy_code);
    if (!version) return '';
    const label = attempts.length > 1 ? `第 ${row.attempt_number} 次` : '版本';
    return `<span class="sub" title="${escapeHtml(version.detail)}">${escapeHtml(label)} ${escapeHtml(version.summary)}</span>`;
  }).join('');
}

function renderBatches() {
  const batches = [...state.batches].sort(latestFirst);
  const previousBatchId = state.selectedBatchId;
  const selected = selectedBatch();
  const batchGrades = taskGrades(state.batchDataFresh ? selected?.items || [] : []);
  const taskMetrics = state.batchMetrics[selected?.batch_id]?.items || {};
  const runs = new Map(state.results.filter(r => r.identity?.batch_id === selected?.batch_id)
    .map(r => [r.identity?.simulation_run_id, r]));
  function itemSteps(item) {
    const run = item.simulation_run_id;
    if (!run || item.retry_pending || item.state === 'queued') return '—';
    const metrics = taskMetrics[item.item_id];
    const usage = runs.get(run) || (metrics?.simulation_run_id === run ? metrics : {});
    return '仿真步 ' + escapeHtml(stepUsageText(withRunBudget(usage, item))) + pythonUsageLine(usage);
  }
  if (selected) {
    state.selectedBatchId = selected.batch_id;
    if (selected.batch_id !== previousBatchId) {
      state.currentItemsPage = 1;
    }
  }
  const batchSelect = document.querySelector('[data-slot="batch-selector"]');
  if (batchSelect) {
    batchSelect.innerHTML = batches.map(batch => `<option value="${escapeHtml(batch.batch_id)}">${escapeHtml(batch.name || batch.batch_id)} · ${escapeHtml(batch.batch_id)}</option>`).join('') || '<option value="">暂无已创建批次</option>';
    batchSelect.value = selected?.batch_id || '';
  }
  const overviewBatchSelect = document.querySelector('[data-slot="current-batch-selector"]');
  if (overviewBatchSelect) {
    overviewBatchSelect.innerHTML = batches.map(batch => `<option value="${escapeHtml(batch.batch_id)}">${escapeHtml(batch.name || batch.batch_id)} · ${escapeHtml(stateText(batch.state))}</option>`).join('') || '<option value="">暂无已创建批次</option>';
    overviewBatchSelect.value = selected?.batch_id || '';
    overviewBatchSelect.disabled = batches.length < 2;
  }
  if (selected) {
    const items = selected.items || [];
    const counts = selected.item_counts || {};
    const controls = [];
    const runStatus = batchRunStatus(selected);
    if (runStatus === 'unknown') controls.push('<button class="button secondary" type="button" disabled>状态同步中</button>');
    else if (runStatus === 'stopping') controls.push('<button class="button batch-running" type="button" disabled>停止中</button>');
    else if (runStatus === 'running') controls.push('<button class="button batch-running" type="button" disabled>运行中</button>');
    else if (selected.state === 'draft' && selected.policy_id) controls.push(`<button class="button" data-batch-action="start" data-batch-id="${escapeHtml(selected.batch_id)}">启动批次</button>`);
    else if (selected.state === 'draft') controls.push('<button class="button secondary" data-go="overview">前往运行总览选择策略</button>');
    else if (runStatus === 'stopped') controls.push(`<button class="button" data-batch-action="start" data-batch-id="${escapeHtml(selected.batch_id)}">启动批次</button>`);
    else if (runStatus === 'completed') controls.push(`<button class="button secondary" data-batch-action="restart" data-batch-id="${escapeHtml(selected.batch_id)}">重新运行全部</button>`);
    if (state.batchDataFresh && ['running', 'queued', 'stopping'].includes(selected.state)) controls.push(`<button class="button danger" data-batch-action="stop" data-batch-id="${escapeHtml(selected.batch_id)}">停止批次</button>`);
    const done = completedCount(selected);
    if ((selected.benchmark_id || 'robodojo') === 'robodojo' && (selected.preset === 'agent_full' || items.length === 1700)) {
      controls.push(`<button class="button secondary" type="button" data-official-summary="${escapeHtml(selected.batch_id)}" ${runStatus === 'completed' ? '' : 'disabled'}>导出官方成绩汇总</button>`);
    }
    const errorCount = items.filter(item => itemVerdict(item) === 'error').length;
    const failureCount = items.filter(item => itemVerdict(item) === 'failed').length;
    const successRate = batchGrades.rate;
    const itemRows = !state.batchDataFresh ? '' : items.map(item => {
      const status = itemStatus(item, selected);
      const retry = canRetryItem(item, selected)
        ? `<button class="text-link" data-retry="${escapeHtml(item.item_id)}" data-batch-id="${escapeHtml(selected.batch_id)}">重试</button>`
        : ['failed', 'exception'].includes(item.state) && Number(item.attempt_number || 0) >= MAX_ITEM_ATTEMPT_COUNT
          ? '<span class="status-text" title="已达到 3 次重试上限">重试耗尽</span>' : '—';
      return `<tr><td>${escapeHtml(item.task_name)}${policyVersionLines(item)}</td><td>${escapeHtml(item.seed)}</td><td>${escapeHtml(String(item.layout_id ?? "默认"))}</td><td>${escapeHtml(workstationLabel(item))}</td><td>${itemSteps(item)}</td><td>${status}</td><td>${retry}</td></tr>`;
    }).join('');
    const pauseNotice = selected.pause_reason?.message
      ? `<p class="batch-pause-reason" title="${escapeHtml(selected.pause_reason.message)}">批次暂停：${escapeHtml(selected.pause_reason.message)}</p>` : '';
    const taskRows = !state.batchDataFresh
      ? '<tr><td colspan="7" class="empty">批次任务状态同步中，请稍候刷新。</td></tr>'
      : itemRows || '<tr><td colspan="7" class="empty">该批次暂无任务</td></tr>';
    document.querySelector('[data-slot="selected-batch"]').innerHTML = `<div class="detail-kv batch-summary"><div><span>批次名称</span><strong>${escapeHtml(selected.name || '—')}</strong></div><div><span>Benchmark / 版本</span><strong>${escapeHtml(benchmarkLabel(selected))}</strong></div><div><span>策略服务</span><strong>${escapeHtml(selected.policy_id || '启动时选择')}</strong></div><div><span>启动时 GPU 配置</span><strong>${escapeHtml(selected.workstation_profile?.name || '沿用当前全局配置')}</strong></div><div><span>完成进度</span><strong>${done} / ${items.length}</strong></div><div><span>成功</span><strong>${items.filter(item => itemVerdict(item) === 'succeeded').length}</strong></div><div><span>失败</span><strong>${failureCount}</strong></div><div><span>异常</span><strong>${errorCount}</strong></div><div><span>成功率</span><strong>${successRate}</strong></div></div>${state.batchDataError ? `<p class="batch-pause-reason">${escapeHtml(state.batchDataError)}</p>` : ''}${pauseNotice}<div class="form-actions batch-controls">${controls.join('')}</div><div class="batch-task-list table-scroll"><table><thead><tr><th>任务</th><th>Seed</th><th>布局</th><th>工位</th><th>用量 / 上限</th><th>状态</th><th>操作</th></tr></thead><tbody>${taskRows}</tbody></table></div>`;
  } else {
    document.querySelector('[data-slot="selected-batch"]').innerHTML = '<div class="empty batch-empty">创建批次后可在这里查看队列和任务状态。</div>';
  }
  const current = selected;
  const currentItems = state.batchDataFresh ? current?.items || [] : [];
  const recordedTasks = new Set(state.results.filter(row => row.identity?.batch_id === current?.batch_id).map(row => row.task_name));
  const taskNames = new Set(currentItems.map(item => item.task_name));
  const groups = new Map();
  for (const item of currentItems) {
    const name = item.task_name || '未命名任务';
    const base = name.replace(/_random$/, '');
    const key = taskNames.has(base) ? base : name;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(item);
  }
  const groupedRows = [...groups.entries()].map(([taskName, items]) => {
    const terminalItems = items.filter(itemTerminal);
    const grades = taskGrades(items);
    const activeCount = items.filter(item => activeEpisodeStates.has(item.state)).length;
    const active = activeCount > 0;
    const errors = items.filter(item => itemVerdict(item) === 'error').length;
    const failures = items.filter(item => itemVerdict(item) === 'failed').length;
    const status = taskGroupStatus(items, current);
    const measuredItems = terminalItems.filter(item => item.duration_seconds != null &&
      taskMetrics[item.item_id]?.inference_seconds != null);
    const durations = measuredItems.map(item => Number(item.duration_seconds)).filter(Number.isFinite);
    const durationText = durations.length
      ? fmtDuration(durations.reduce((sum, value) => sum + value, 0) / durations.length)
      : active ? '运行中' : '暂无数据';
    const inference = measuredItems.map(item => Number(taskMetrics[item.item_id].inference_seconds));
    const terminalMetrics = terminalItems.map(item => taskMetrics[item.item_id]).filter(Boolean);
    const tokenRows = terminalMetrics.filter(row => row.input_tokens != null);
    const tokens = tokenRows.length
      ? tokenRows.reduce((sum, row) => sum + Number(row.input_tokens || 0), 0) / tokenRows.length : null;
    const costs = terminalMetrics.map(row => row.cost_usd).filter(value => value != null).map(Number);
    const cost = tokenRows.length && costs.length === tokenRows.length
      ? costs.reduce((sum, value) => sum + value, 0) / costs.length : null;
    const variants = [...new Set(items.map(item => item.task_name))].sort().map(name => {
      const rows = items.filter(item => item.task_name === name);
      const hasRecords = recordedTasks.has(name) || rows.some(item => activeEpisodeStates.has(item.state) || item.result_id);
      return {name, label: name?.endsWith('_random') ? 'random' : '普通',
        grades: rows.length === items.length ? grades : taskGrades(rows), hasRecords};
    });
    const breakdown = field => variants.length === 1 ? '' : `<span class="sub">${variants.map(v => `${v.label} ${v.grades[field]}`).join(' · ')}</span>`;
    const links = variants.map(v => `<button class="text-link" data-episode-task="${escapeHtml(v.name)}" data-episode-batch="${escapeHtml(current.batch_id)}"${v.hasRecords ? '' : ' disabled'}>${variants.length > 1 ? v.label + '版记录' : '查看任务记录'}</button>`).join('<br>');
    const total = grades.scored ? `<span class="sub">累计 ${gradeNumber.format(grades.points)} / ${grades.scored * 100}</span>` : '';
    return `<tr><td data-label="任务"><strong>${escapeHtml(taskName)}</strong></td>
      <td data-label="进度">已处理 ${terminalItems.length}/${items.length}${active ? ` · ${activeCount} 进行中` : ''}<span class="sub">${grades.successes} 成功 · ${failures} 失败 · ${errors} 异常</span>${items.length === 1 && items[0].simulation_run_id ? `<span class="sub">${itemSteps(items[0])}</span>` : ''}</td>
      <td data-label="成功率">${grades.rate}${grades.judged ? ` <small>(${grades.successes}/${grades.judged})</small>` : ''}${breakdown('rate')}</td>
      <td data-label="分数">${grades.scored ? `均分 ${grades.average}` : '—'}${total}${breakdown('average')}</td>
      <td data-label="状态">${tag(status)}</td><td data-label="平均仿真耗时">${durationText}</td><td data-label="平均推理耗时">${inference.length ? fmtDuration(inference.reduce((sum, value) => sum + value, 0) / inference.length) : '暂无数据'}</td><td data-label="Token 输入量">${tokenRows.length ? fmtTokens(tokens) : '暂无数据'}</td><td data-label="Token 成本">${cost == null ? '暂无数据' : fmtCost(cost)}</td><td data-label="操作">${links}</td></tr>`;
  });
  const itemPageSize = 10;
  const itemPageCount = Math.max(1, Math.ceil(groups.size / itemPageSize));
  state.currentItemsPage = Math.max(1, Math.min(state.currentItemsPage, itemPageCount));
  const itemPageStart = (state.currentItemsPage - 1) * itemPageSize;
  document.querySelector('[data-slot="current-batch-caption"]').textContent = current
    ? `批次名称：${current.name || '未命名批次'} · 批次 ID：${current.batch_id} · ${benchmarkLabel(current)}` +
      (state.batchDataFresh && Array.isArray(current.items) ? ` · 本批已判 ${batchGrades.judged} 局，成功率 ${batchGrades.rate} · 均分 ${batchGrades.average}` : '')
    : '暂无批次';
  const runStatus = batchRunStatus(current);
  const batchControls = [];
  if (!current) {
    batchControls.push('<button class="button" type="button" disabled>暂无批次</button>');
  } else if (!state.batchDataFresh) {
    batchControls.push('<button class="button secondary" type="button" disabled>状态同步中</button>');
  } else if (['running', 'queued'].includes(runStatus)) {
    batchControls.push(`<button class="button danger" data-batch-action="stop" data-batch-id="${escapeHtml(current.batch_id)}">停止</button>`);
  } else if (runStatus === 'stopping') {
    batchControls.push('<button class="button batch-running" type="button" disabled>停止中</button>');
  } else if (current.state === 'draft' && !current.policy_id) {
    const checkedPackages = new Map(state.policyCatalog.map(candidate => [candidate.policy_id, candidate]));
    const available = state.policies.filter(policy => policyReady(policy) && checkedPackages.get(policy.policy_id)?.available === true);
    if (!state.selectedPolicyId || !available.some(policy => policy.policy_id === state.selectedPolicyId)) state.selectedPolicyId = available[0]?.policy_id || null;
    const options = available.map(policy => `<option value="${escapeHtml(policy.policy_id)}" ${policy.policy_id === state.selectedPolicyId ? 'selected' : ''}>${escapeHtml(policy.policy_name || policy.policy_id)}</option>`).join('');
    batchControls.push(`<select class="batch-selector" id="current-policy-select" aria-label="选择本批次策略服务" ${available.length ? '' : 'disabled'}>${options || '<option value="">没有通过检查的可用策略</option>'}</select>`);
    batchControls.push(`<button class="button" data-batch-action="start" data-batch-id="${escapeHtml(current.batch_id)}" ${available.length ? '' : 'disabled'}>选择策略并启动</button>`);
  } else if (['stopped', 'paused'].includes(current.state)) {
    batchControls.push(`<button class="button" data-batch-action="start" data-batch-id="${escapeHtml(current.batch_id)}">恢复 / 重跑</button>`);
  } else if (['completed', 'failed', 'cancelled'].includes(current.state)) {
    batchControls.push(`<button class="button secondary" data-batch-action="restart" data-batch-id="${escapeHtml(current.batch_id)}">重新运行</button>`);
  } else if (current.state === 'draft') {
    batchControls.push(`<button class="button" data-batch-action="start" data-batch-id="${escapeHtml(current.batch_id)}">启动批次</button>`);
  }
  document.querySelector('[data-slot="current-batch-actions"]').innerHTML = batchControls.join('');
  const taskPageEnd = Math.min(itemPageStart + itemPageSize, groups.size);
  const pageRows = groupedRows.slice(itemPageStart, itemPageStart + itemPageSize).join('');
  document.querySelector('[data-slot="current-items"]').innerHTML = pageRows || `<tr><td colspan="10" class="empty">${state.batchDataFresh ? '当前批次暂无任务' : '批次任务状态同步中，请稍候刷新。'}</td></tr>`;
  document.querySelector('[data-slot="current-items-pagination"]').innerHTML = groups.size > itemPageSize
    ? `<span>${itemPageStart + 1}–${taskPageEnd} / ${groups.size} 个任务</span><div><button class="result-page-arrow" data-current-items-page="-1" aria-label="上一页"${state.currentItemsPage <= 1 ? ' disabled' : ''}>‹</button><span>第 ${state.currentItemsPage} / ${itemPageCount} 页</span><button class="result-page-arrow" data-current-items-page="1" aria-label="下一页"${state.currentItemsPage >= itemPageCount ? ' disabled' : ''}>›</button></div>`
    : `<span>${groups.size ? `${itemPageStart + 1}–${taskPageEnd} / ${groups.size} 个任务` : '暂无任务'}</span>`;
  renderBatchFilter();
}

function renderBatchFilter() {
  const select = document.querySelector('[data-filter="batch"]');
  if (!select) return;
  const current = select.value;
  const batchIds = [...new Set([...state.batches.map(batch => batch.batch_id), ...state.results.map(result => result.identity?.batch_id)].filter(Boolean))];
  select.innerHTML = `<option value="">所有批次</option>${batchIds.map(id => `<option value="${escapeHtml(id)}">${escapeHtml(id)}</option>`).join('')}`;
  if (batchIds.includes(current)) select.value = current;
}

function showBatchStartChoice(batchId) {
  let dialog = document.getElementById('batch-start-dialog');
  if (!dialog) {
    dialog = document.createElement('dialog');
    dialog.id = 'batch-start-dialog';
    dialog.className = 'batch-dialog';
    dialog.innerHTML = `<h2>启动已停止的批次</h2><p>选择继续上次未完成的任务，或重新运行全部任务。</p><div class="form-actions"><button class="button" data-start-choice="resume">继续未完成任务</button><button class="button secondary" data-start-choice="restart">重新运行全部</button><button class="button quiet" data-start-choice="cancel">取消</button></div>`;
    document.body.append(dialog);
  }
  dialog.dataset.batchId = batchId;
  dialog.showModal();
}

function showBatchRestartChoice(batchId) {
  let dialog = document.getElementById('batch-restart-dialog');
  if (!dialog) {
    dialog = document.createElement('dialog');
    dialog.id = 'batch-restart-dialog';
    dialog.className = 'batch-dialog';
    dialog.innerHTML = `<h2>重新运行批次</h2><p>如何处理这批任务已有的结果记录？覆盖会删除已有结果、过程文件和关联视频。</p><div class="form-actions"><button class="button danger" data-restart-choice="overwrite">覆盖已有记录</button><button class="button secondary" data-restart-choice="preserve">保留已有记录</button><button class="button quiet" data-restart-choice="cancel">取消</button></div>`;
    document.body.append(dialog);
  }
  dialog.dataset.batchId = batchId;
  dialog.showModal();
}

async function restartBatch(batchId, overwriteExisting) {
  try {
    await post(`/batches/${encodeURIComponent(batchId)}/restart`, {
      overwrite_existing: overwriteExisting,
    });
    toast(overwriteExisting ? '已覆盖旧记录并重新排队' : '已保留旧记录并重新排队');
    await syncBatchDetail(batchId).catch(() => null);
    await refreshAll();
  } catch (error) {
    const current = await syncBatchDetail(batchId).catch(() => null);
    if (current && batchActionConfirmed(current, 'restart')) toast('操作响应异常，但已核实批次状态并同步记录');
    else toast(`批次操作未能确认：${error.message}；正在等待状态同步`, true);
    await refreshAll();
  }
}

function renderResults() {
  const batchFilter = document.querySelector('[data-filter="batch"]')?.value || '';
  const resultFilter = document.querySelector('[data-filter="result"]')?.value || '';
  const rows = state.results.filter(result => {
    const identity = result.identity || {};
    if (batchFilter && identity.batch_id !== batchFilter) return false;
    const success = result.result?.success;
    const exception = isRuntimeException(result.result);
    if (resultFilter === 'succeeded' && success !== true) return false;
    if (resultFilter === 'failed' && (success !== false || exception)) return false;
    if (resultFilter === 'error' && !exception) return false;
    if (resultFilter === 'pending' && result.simulation_status === 'finished') return false;
    return true;
  });
  const sortedRows = rows.sort((a, b) => latestFirst(
    {updated_at: a.finished_at || a.updated_at || a.created_at},
    {updated_at: b.finished_at || b.updated_at || b.created_at},
  ));
  const pageSize = 10;
  const pageCount = Math.max(1, Math.ceil(sortedRows.length / pageSize));
  state.resultsPage = Math.min(Math.max(1, state.resultsPage), pageCount);
  const first = (state.resultsPage - 1) * pageSize;
  const pageRows = sortedRows.slice(first, first + pageSize);
  document.querySelector('[data-slot="result-count"]').textContent = `${sortedRows.length} 条结果记录`;
  document.querySelector('[data-slot="results"]').innerHTML = pageRows.map(result => {
    const identity = result.identity || {};
    const verdict = tag(resultVerdict(result.result, 'queued'));
    const artifacts = result.artifacts || [];
    const report = artifacts.some(item => item.kind === 'result' || ['_result.json', 'result.json'].includes(item.filename)) ? '已登记' : '未收集';
    const video = result.video_status || (artifacts.some(item => item.kind === 'video') ? 'uploaded' : 'unknown');
    return `<tr><td class="batch-id">${escapeHtml(result.result_id || identity.simulation_run_id)}</td><td>${escapeHtml(result.task_name)}<span class="sub">${escapeHtml(benchmarkLabel(identity))}</span></td><td class="batch-id">${escapeHtml(identity.batch_id)}</td><td>${escapeHtml(result.policy_id)}${policyVersionLines(result)}</td><td>${escapeHtml(workstationLabel({workstation_id: identity.workstation_id, resource_pool_id: identity.resource_pool_id}))}</td><td>${verdict}<span class="sub">仿真步 / 上限 ${escapeHtml(episodeStepUsage(result))}</span>${pythonUsageLine(result)}</td><td>${escapeHtml(report)}</td><td>${escapeHtml(stateText(video))}</td><td>${escapeHtml(fmtTime(result.finished_at || result.updated_at || result.created_at))}</td><td><button class="text-link" data-episode-open="${escapeHtml(episodeKey(result))}">查看任务记录</button></td></tr>`;
  }).join('') || '<tr><td colspan="10" class="empty">当前筛选下没有结果</td></tr>';
  const pageWindow = new Set([1, pageCount, ...Array.from({length: Math.min(5, pageCount)}, (_, i) =>
    Math.max(1, Math.min(pageCount, state.resultsPage - 2 + i)))]);
  const pageItems = [...pageWindow].sort((a, b) => a - b);
  let previous = 0;
  const pageButtons = pageItems.map(page => {
    const gap = page - previous > 1 ? '<span class="pagination-gap">…</span>' : '';
    previous = page;
    return `${gap}<button class="result-page${page === state.resultsPage ? ' active' : ''}" data-results-page="${page}" aria-label="第 ${page} 页"${page === state.resultsPage ? ' aria-current="page"' : ''}>${page}</button>`;
  }).join('');
  const shown = sortedRows.length ? `${first + 1}–${Math.min(first + pageSize, sortedRows.length)}` : '0';
  document.querySelector('[data-slot="result-pagination"]').innerHTML = `<span class="pagination-count">${shown} / ${sortedRows.length} 条</span><div class="pagination-pages"><button class="result-page-arrow" data-results-page="${state.resultsPage - 1}" aria-label="上一页"${state.resultsPage <= 1 ? ' disabled' : ''}>‹</button>${pageButtons}<button class="result-page-arrow" data-results-page="${state.resultsPage + 1}" aria-label="下一页"${state.resultsPage >= pageCount ? ' disabled' : ''}>›</button></div>`;
}

function episodeKey(result) {
  const identity = result.identity || {};
  return `${identity.batch_id || ''}/${result.result_id || identity.simulation_run_id || ''}`;
}

function isOptimisticallyDeleted(result) {
  const batchId = result.identity?.batch_id;
  return state.optimisticDeletedBatches.has(batchId) || state.optimisticDeletedRecords.has(episodeKey(result));
}

function setResultIndex(response) {
  state.results = (response.results || []).filter(result => !isOptimisticallyDeleted(result));
  state.resultsTruncated = Boolean(response.has_more);
  state.fullResultBatch = null;
  state.resultsAt = Date.now();
  state.refreshAt.results = state.resultsAt;
}

async function refreshResultIndex() {
  if (state.resultsLoading) return;
  state.resultsLoading = true;
  try {
    const response = await api('/results?limit=500');
    setResultIndex(response);
    const view = document.querySelector('.view.active')?.id;
    if (view === 'view-overview') renderBatches();
    if (view === 'view-results') renderResults();
    if (view === 'view-episodes') renderEpisodePage();
  } catch {
    // The next foreground refresh retries this index without blocking the shell.
  } finally {
    state.resultsLoading = false;
  }
}

function showEpisodeDeleteDialog(kind, batchId, resultId = '') {
  const dialog = document.getElementById('episode-delete-dialog');
  if (!dialog) return;
  dialog.dataset.kind = kind;
  dialog.dataset.batchId = batchId;
  dialog.dataset.resultId = resultId;
  const result = state.results.find(row => row.identity?.batch_id === batchId && row.result_id === resultId);
  const count = state.results.filter(row => row.identity?.batch_id === batchId).length;
  document.querySelector('[data-slot="delete-title"]').textContent = kind === 'batch' ? '删除批次' : '删除任务记录';
  document.querySelector('[data-slot="delete-message"]').textContent = kind === 'batch'
    ? `将永久删除批次「${episodeBatchName(batchId)}」及其 ${count} 条任务记录、结果产物和关联视频。此操作不可恢复。`
    : `将永久删除「${result?.task_name || resultId}」Seed ${result?.seed ?? '—'} 的结果记录、产物和关联视频。此操作不可恢复。`;
  dialog.showModal();
}

function confirmEpisodeDelete() {
  const dialog = document.getElementById('episode-delete-dialog');
  if (!dialog || !dialog.open) return;
  const {kind, batchId, resultId} = dialog.dataset;
  const deletingBatch = kind === 'batch';
  const deletingResult = state.results.find(row => row.identity?.batch_id === batchId && row.result_id === resultId);
  for (const key of state.episodeCache.keys()) {
    if (deletingBatch ? key.startsWith(`${batchId}/`) : key === `${batchId}/${resultId}`) state.episodeCache.delete(key);
  }
  const requestPath = deletingBatch
    ? `/batches/${encodeURIComponent(batchId)}`
    : `/results/${encodeURIComponent(batchId)}/${encodeURIComponent(resultId)}`;
  if (deletingBatch) state.optimisticDeletedBatches.add(batchId);
  else state.optimisticDeletedRecords.add(`${batchId}/${resultId}`);

  state.results = state.results.filter(row => row.identity?.batch_id !== batchId ||
    (!deletingBatch && episodeKey(row) !== `${batchId}/${resultId}`));
  if (deletingBatch) {
    state.batches = state.batches.filter(row => row.batch_id !== batchId);
    if (state.selectedBatchId === batchId) state.selectedBatchId = null;
    resetEpisodeSelection(null);
  } else {
    const itemId = deletingResult?.identity?.item_id;
    if (itemId) {
      state.batches = state.batches.map(batch => batch.batch_id === batchId
        ? {...batch, items: (batch.items || []).filter(item => item.item_id !== itemId)}
        : batch);
    }
    if (state.selectedEpisodeKey === `${batchId}/${resultId}`) resetEpisodeSelection(batchId);
  }

  dialog.close();
  episodeRoute({replace: true});
  renderBatches();
  renderResults();
  renderEpisodePage();
  toast('已删除，正在后台清理结果和视频文件');

  api(requestPath, {method: 'DELETE'}).then(async () => {
    await refreshAll();
    setTimeout(() => {
      if (deletingBatch) state.optimisticDeletedBatches.delete(batchId);
      else state.optimisticDeletedRecords.delete(`${batchId}/${resultId}`);
    }, 60_000);
  }).catch(error => {
    if (deletingBatch) state.optimisticDeletedBatches.delete(batchId);
    else state.optimisticDeletedRecords.delete(`${batchId}/${resultId}`);
    toast(`删除失败，记录已恢复：${error.message}`, true);
    const reload = () => state.busy ? setTimeout(reload, 150) : refreshAll();
    reload();
  });
}

function artifactUrl(result, artifact) {
  const identity = result.identity || {};
  return `/api/results/${encodeURIComponent(identity.batch_id)}/${encodeURIComponent(result.result_id)}/artifacts/${encodeURIComponent(artifact.filename)}`;
}

function replayText(event) {
  if (event.type === 'user') return event.text || '';
  if (event.type === 'assistant') return event.text || '';
  if (event.type === 'function_call') return [event.reasoning, event.code].filter(Boolean).join('\n');
  if (event.type === 'tool_output') return event.text || '';
  return event.reason || event.status || '';
}

function replayMarkdown(value) {
  const source = String(value || '');
  if (!window.marked) return `<p>${escapeHtml(source).replace(/\n/g, '<br>')}</p>`;
  const renderer = new marked.Renderer();
  renderer.html = token => escapeHtml(typeof token === 'string' ? token : token.text || '');
  renderer.link = function(token) {
    const href = String(token.href || '').trim();
    if (!/^(https?:|mailto:)/i.test(href)) return escapeHtml(token.text || '');
    return `<a href="${escapeHtml(href)}" target="_blank" rel="noopener noreferrer">${this.parser.parseInline(token.tokens || [])}</a>`;
  };
  renderer.image = token => {
    const source = safeReplayImageSource(token.href);
    if (!source) return '';
    return `<img src="${escapeHtml(source)}" alt="${escapeHtml(token.text || '策略消息图片')}" loading="lazy" data-replay-image>`;
  };
  return marked.parse(source, {renderer, breaks: true});
}

function renderResultValue(value, depth = 0) {
  if (Array.isArray(value)) {
    if (!value.length) return '<span class="episode-result-empty">空列表</span>';
    return `<div class="episode-result-array">${value.map((item, index) => `<div class="episode-result-array-item"><span class="episode-result-index">${index + 1}</span><div>${renderResultValue(item, depth + 1)}</div></div>`).join('')}</div>`;
  }
  if (value && typeof value === 'object') {
    const fields = Object.entries(value).filter(([key]) => !['detail', 'details'].includes(key.trim().toLowerCase()));
    if (!fields.length) return '<span class="episode-result-empty">无字段</span>';
    return `<div class="episode-result-object${depth ? ' is-nested' : ''}"><div class="episode-result-fields">${fields.map(([key, item]) => `<div class="episode-result-field"><div class="episode-result-key">${escapeHtml(key)}</div><div class="episode-result-value">${renderResultValue(item, depth + 1)}</div></div>`).join('')}</div></div>`;
  }
  if (value === null) return '<span class="episode-result-null">null</span>';
  if (typeof value === 'boolean') return `<span class="episode-result-boolean">${value ? '是' : '否'}</span>`;
  return `<span>${escapeHtml(String(value))}</span>`;
}

function safeReplayImageSource(value) {
  const source = String(value || '').trim();
  if (/^\/api\/batches\/[\w.-]+\/live-progress\/[\w.-]+\/images\/(?:steps|card|images)\/[\w%./-]+$/.test(source) && !source.includes('..')) return source;
  if (/^https?:\/\//i.test(source) || /^\/api\/results\/[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+\/artifacts\/[A-Za-z0-9_.-]+$/.test(source)) return source;
  if (/^data:image\/(?:png|jpeg|webp|gif);base64,/i.test(source) && source.length <= 3_000_000) return source;
  return '';
}

function renderReplayImages(images = []) {
  if (!Array.isArray(images)) return '';
  const rows = images.map(image => {
    const source = safeReplayImageSource(typeof image === 'string' ? image : image?.src);
    if (!source) return '';
    const alt = typeof image === 'string' ? '策略消息图片' : image.alt || '策略消息图片';
    return `<figure><img src="${escapeHtml(source)}" alt="${escapeHtml(alt)}" loading="lazy" data-replay-image></figure>`;
  }).join('');
  return rows ? `<div class="episode-image-grid">${rows}</div>` : '';
}

function framePlayerMarkup(observationStep) {
  const id = `episode-frame-${state.episodeFramePlayerIndex++}`;
  return `<div class="episode-frame-player" data-frame-player="${id}" data-observation-step="${observationStep}" data-frame-initialized="false"><div class="episode-frame-stage"><div class="episode-frame-placeholder">展开后读取仿真帧</div><img alt="仿真帧" decoding="async" data-frame-image hidden></div><div class="episode-frame-controls" hidden><button type="button" class="button secondary" data-frame-play aria-label="播放仿真帧">播放</button><select data-frame-camera aria-label="仿真相机"></select><input type="range" min="0" max="0" value="0" data-frame-seek aria-label="仿真帧进度"><output data-frame-position></output></div></div>`;
}

async function loadEpisodeFrames(player) {
  if (!player || player.dataset.frameInitialized !== 'false') return;
  player.dataset.frameInitialized = 'loading';
  const requestId = Number(player.dataset.frameRequest || 0) + 1;
  player.dataset.frameRequest = String(requestId);
  const placeholder = player.querySelector('.episode-frame-placeholder');
  if (placeholder) placeholder.textContent = '正在读取仿真帧索引…';
  const identity = state.selectedEpisodeData?.identity || {};
  try {
    const response = liveEpisode
      ? {frames: (liveEpisode.frames || []).filter(f => String(f.observation_step) === player.dataset.observationStep)}
      : await api(`/results/${encodeURIComponent(identity.batch_id)}/${encodeURIComponent(state.selectedEpisodeData.result_id)}/frames/${player.dataset.observationStep}`);
    if (!player.isConnected || player.dataset.frameRequest !== String(requestId)) return;
    if (!applyEpisodeFrames(player, response.frames || []) && !liveEpisode) player.remove();
  } catch {
    if (player.dataset.frameRequest === String(requestId)) player.remove();
  }
}

function applyEpisodeFrames(player, frames, followLatest = false) {
  const cameras = {};
  for (const frame of frames) {
    for (const [camera, src] of Object.entries(frame.images || {})) {
      (cameras[camera] ||= []).push({sim_step: frame.sim_step, observation_step: frame.observation_step, src});
    }
  }
  const available = Object.keys(cameras);
  if (!available.length) {
    player.dataset.frameInitialized = 'false';
    return false;
  }
  const cameraSelect = player.querySelector('[data-frame-camera]');
  const selected = cameras[cameraSelect.value] ? cameraSelect.value : available.includes('cam_head') ? 'cam_head' : available[0];
  const seek = player.querySelector('[data-frame-seek]');
  const follow = followLatest && player.dataset.playing !== 'true' && Number(seek.value) >= Number(seek.max);
  state.episodeFramePlayers.set(player.dataset.framePlayer, cameras);
  if ([...cameraSelect.options].map(o => o.value).join() !== available.join()) {
    cameraSelect.innerHTML = available.map(camera => `<option value="${escapeHtml(camera)}">${escapeHtml(camera.replace(/^cam_/, '').replaceAll('_', ' '))}</option>`).join('');
  }
  cameraSelect.value = selected;
  player.querySelector('.episode-frame-controls').hidden = false;
  player.dataset.frameInitialized = 'true';
  const placeholder = player.querySelector('.episode-frame-placeholder');
  if (placeholder) placeholder.hidden = true;
  const index = follow ? cameras[selected].length - 1 : Number(seek.value);
  updateEpisodeFrame(player, index);
  preloadEpisodeFrames(player, cameras[selected], index);
  return true;
}

function updateEpisodeFrame(player, index) {
  const cameras = state.episodeFramePlayers.get(player?.dataset.framePlayer);
  const camera = player?.querySelector('[data-frame-camera]')?.value;
  const frames = cameras?.[camera];
  if (!frames?.length) return;
  const current = Math.max(0, Math.min(frames.length - 1, Number(index) || 0));
  const frame = frames[current];
  const image = player.querySelector('[data-frame-image]');
  const placeholder = player.querySelector('.episode-frame-placeholder');
  const seek = player.querySelector('[data-frame-seek]');
  if (image.getAttribute('src') !== frame.src) image.src = frame.src;
  const position = frame.sim_step == null ? `观测 ${frame.observation_step ?? current + 1}` : `仿真步 ${frame.sim_step}`;
  image.alt = `${camera} · ${position}`;
  image.hidden = false;
  if (placeholder) placeholder.hidden = true;
  seek.max = String(frames.length - 1);
  seek.value = String(current);
  player.querySelector('[data-frame-position]').textContent = `${current + 1} / ${frames.length} · ${position}`;
}

function preloadEpisodeFrames(player, frames, start, count = 4) {
  if (!player._frameDecodeCache) player._frameDecodeCache = new Map();
  const cache = player._frameDecodeCache;
  for (let offset = 0; offset < count; offset++) {
    const frame = frames[start + offset];
    if (!frame || cache.has(frame.src)) continue;
    const image = new Image();
    image.decoding = 'async';
    image.src = frame.src;
    const decoded = image.decode ? image.decode().catch(() => image) : new Promise(resolve => {
      image.onload = image.onerror = () => resolve(image);
    });
    cache.set(frame.src, decoded);
  }
  while (cache.size > 8) cache.delete(cache.keys().next().value);
}

function playEpisodeFrames(player) {
  pauseEpisodeVideos();
  const cameras = state.episodeFramePlayers.get(player.dataset.framePlayer);
  const frames = cameras?.[player.querySelector('[data-frame-camera]')?.value];
  if (!frames?.length) return;
  const seek = player.querySelector('[data-frame-seek]');
  if (Number(seek.value) >= frames.length - 1) seek.value = '0';
  updateEpisodeFrame(player, seek.value);
  const button = player.querySelector('[data-frame-play]');
  button.textContent = '暂停';
  player.dataset.playing = 'true';
  const active = {element: player, timer: null, animationFrame: null};
  activeEpisodeFramePlayer = active;
  let previous = performance.now();
  const advance = async now => {
    if (!player.isConnected || player.closest('details')?.open === false || activeEpisodeFramePlayer !== active) return pauseEpisodeVideos();
    if (now - previous < 200) {
      active.animationFrame = requestAnimationFrame(advance);
      return;
    }
    const current = Number(seek.value);
    if (current >= frames.length - 1) return pauseEpisodeVideos();
    const next = current + 1;
    previous = now;
    preloadEpisodeFrames(player, frames, next);
    const decoded = player._frameDecodeCache?.get(frames[next].src);
    if (decoded) await decoded;
    if (activeEpisodeFramePlayer !== active || !player.isConnected) return;
    updateEpisodeFrame(player, next);
    if (next >= frames.length - 1) return pauseEpisodeVideos();
    active.animationFrame = requestAnimationFrame(advance);
  };
  active.animationFrame = requestAnimationFrame(advance);
}

function replayCode(value) {
  const rawLines = String(value || '').replace(/\t/g, '    ').split('\n');
  const nonEmpty = rawLines.filter(line => line.trim());
  const commonIndent = nonEmpty.length ? Math.min(...nonEmpty.map(line => line.match(/^ */)[0].length)) : 0;
  const dedented = rawLines.map(line => line.trim() ? line.slice(commonIndent) : '');
  const widths = dedented.filter(line => line.trim()).map(line => line.match(/^ */)[0].length).filter(Boolean);
  const indentUnit = widths.reduce((divisor, width) => {
    let a = divisor, b = width;
    while (b) [a, b] = [b, a % b];
    return a;
  }, 0) || 4;
  const code = dedented.map(line => {
    if (!line.trim()) return '';
    const indent = line.match(/^ */)[0].length;
    return ' '.repeat(Math.round(indent / indentUnit) * 4) + line.slice(indent);
  }).join('\n');
  const highlighted = window.hljs ? hljs.highlight(code, {language: 'python'}).value : escapeHtml(code);
  const lines = highlighted.split('\n');
  return `<pre class="episode-code"><code class="language-python">${lines.map((line, index) => `<span class="code-line"><i>${index + 1}</i><span>${line || ' '}</span></span>`).join('')}</code></pre>`;
}

function replayGroups(events) {
  const groups = [];
  for (const row of events) {
    if (row.type === 'tool_output') {
      const previous = groups.at(-1);
      if (previous?.type === 'function_call' && !previous.output) { previous.output = row; continue; }
    }
    groups.push({...row});
  }
  return groups;
}

function renderReplay(replay) {
  pauseEpisodeVideos();
  state.episodeFramePlayers.clear();
  if (!replay?.available) return `<div class="episode-tui-empty"><strong>策略交互记录未收集</strong><span>${escapeHtml(replay?.reason || '结果目录中未找到 TUI 消息产物。')} 当前已登记的结果、视频和执行日志仍可在右侧查看。</span></div>`;
  const events = Array.isArray(replay.events)
    ? replay.events.filter(row => row && typeof row === 'object' && !Array.isArray(row))
    : [];
  let promptRendered = false;
  return `<div class="episode-tui-stream">${replayGroups(events).map((row, index) => {
    const type = row.type || 'event';
    const initialPrompt = type === 'user' && !promptRendered;
    if (initialPrompt) promptRendered = true;
    return renderReplayEntry(row, index, initialPrompt);
  }).join('')}</div>`;
}

function renderOpeningPrompt(row, text) {
  const fold = (title, content) => `<details class="episode-prompt-fold"><summary>${title}</summary><div class="episode-prompt-scroll episode-markdown">${replayMarkdown(content)}</div></details>`;
  if (row.system_text) {
    return fold('SYSTEM · 系统提示词', row.system_text) + fold('USER · 任务输入', text);
  }
  return fold('任务输入与策略提示词' + (row.source === 'prompt.txt' ? ' · 从 prompt.txt 恢复，配图取自开场记录' : ''), text);
}

function renderReplayEntry(row, index, initialPrompt) {
  const type = row.type || 'event';
  const label = ({user: initialPrompt && row.system_text ? '首轮输入' : 'USER', assistant: 'ASSISTANT', function_call: `ASSISTANT · CELL ${String((row.index ?? index) + 1).padStart(3, '0')}`, tool_output: 'TOOL OUTPUT', episode_result: 'EPISODE RESULT'})[type] || type.toUpperCase();
  const cls = ({user: 'user', assistant: 'assistant', function_call: 'call', tool_output: 'output', episode_result: 'result'})[type] || 'assistant';
  const body = type === 'function_call' ? '' : replayText(row);
  const steps = Array.isArray(row.steps) ? row.steps.filter(step => step && typeof step === 'object' && !Array.isArray(step)) : [];
  const primitiveSteps = steps.length ? `<details class="episode-steps-fold"><summary>原语步 <small>${steps.length} 步</small></summary><div class="episode-primitive-list">${steps.map((step, i) => `<details class="episode-primitive${step.observation_step ? ' observation-step' : ' action-step'}"><summary><span class="primitive-check">${step.ok === false || step.error ? '!' : '✓'}</span><span>原语步 ${String(step.observation_step || i + 1).padStart(3, '0')} · <code>robo.${escapeHtml(step.tool || step.name || 'unknown')}</code></span><small>${step.elapsed_s == null ? '—' : `${Number(step.elapsed_s).toFixed(2)}s`}${step.env_steps == null ? '' : ` · ${escapeHtml(step.env_steps)} 仿真步`}</small></summary>${renderReplayImages(step.observation_images || step.images || [])}${step.observation_step ? framePlayerMarkup(step.observation_step) : ''}<pre>${escapeHtml(JSON.stringify(step.summary || step.error || {...step, simulation_frames: undefined}, null, 2))}</pre></details>`).join('')}</div></details>` : '';
  const output = row.output ? `<details class="episode-tool-result"><summary>执行结果</summary><pre>${escapeHtml(row.output.text || '无输出内容')}</pre>${renderReplayImages(row.output.images || [])}</details>` : '';
  const extra = type === 'function_call' ? `${row.text ? `<div class="episode-markdown">${replayMarkdown(row.text)}</div>` : ''}<details class="episode-code-fold"><summary><span>Python cell</span><small>${String(row.code || '').split('\n').length} 行</small></summary>${replayCode(row.code || '# Python cell 代码未随结果上传。')}</details>${primitiveSteps}${output}${row.steps?.length ? `<div class="episode-step-count">${row.steps.length} 个原语步骤 · ${escapeHtml(row.turn?.elapsed_s == null ? '耗时未知' : `${Number(row.turn.elapsed_s).toFixed(2)}s`)}</div>` : ''}` : '';
  const extraDetails = row.reasoning ? `<details class="episode-reasoning"><summary>查看策略推理</summary><pre>${escapeHtml(row.reasoning)}</pre></details>` : '';
  const eventImages = Array.isArray(row.images) ? row.images : [];
  const imageNotice = type === 'user' && eventImages.length > 0
    && /^Images returned by tool call .+; they are not part of the text result\.$/s.test(String(body || '').trim());
  const text = imageNotice ? '' : String(body || '');
  const bodyHtml = initialPrompt
    ? renderOpeningPrompt(row, text)
    : text.length > 1600 && type === 'tool_output'
      ? `<details class="episode-long-text"><summary>工具输出 · ${text.length.toLocaleString()} 字符<span>展开全文</span></summary><pre>${escapeHtml(text)}</pre></details>`
    : text ? ['assistant', 'user'].includes(type) ? `<div class="episode-markdown">${replayMarkdown(text)}</div>` : `<pre>${escapeHtml(text)}</pre>` : type === 'function_call' || eventImages.length ? '' : '<span class="muted">无文本内容</span>';
  const images = renderReplayImages(eventImages);
  return `<article class="episode-tui-entry ${cls}"><div class="episode-tui-role"><span>${label}</span><small>${escapeHtml(row.turn?.elapsed_s == null ? '' : `${Number(row.turn.elapsed_s).toFixed(2)}s`)}</small></div><div class="episode-tui-body">${bodyHtml}${images}${extra}${extraDetails}</div></article>`;
}

function renderNodes() {
  const slot = document.querySelector('[data-slot="node-details"]');
  slot.innerHTML = state.nodes.map(node => {
    const pools = node.resource_pools || [];
    const occupied = (node.workstations || []).filter(station => station.current_execution_id || ['reserved', 'preparing', 'running', 'cleaning'].includes(station.state)).length;
    const metadata = node.metadata || {};
    const runtime = metadata.runtime || {};
    const runtimeProcesses = runtime.processes || [];
    const host = metadata.host || {};
    const load = host.cpu_load_1m_5m_15m || [];
    const runtimeHtml = `<div class="detail-kv"><div><span>运行时</span><strong>${runtime.ready === true ? '就绪' : runtime.ready === false ? '未就绪' : '未知'} · ${escapeHtml(runtime.runtime_version || '版本未知')}</strong></div><div><span>节点 Agent</span><strong>${escapeHtml(metadata.agent || '—')} · ${escapeHtml(metadata.agent_version || '—')}</strong></div><div><span>受管容器</span><strong>${runtimeProcesses.length ? runtimeProcesses.map(item => `${escapeHtml(item.gpu_index ?? '?')}: ${escapeHtml(item.state || 'unknown')}`).join(' · ') : '暂无进程数据'}</strong></div><div><span>GPU 采样</span><strong>${(metadata.gpu_samples || []).length} 张 · ${escapeHtml(fmtTime((metadata.gpu_samples || [])[0]?.observed_at))}</strong></div><div><span>主机名</span><strong>${escapeHtml(host.hostname || '—')}</strong></div><div><span>系统负载</span><strong>${load.length ? load.map(value => Number(value).toFixed(2)).join(' / ') : '—'} · 1 / 5 / 15 分钟</strong></div><div><span>主机内存</span><strong>${host.memory_available_mib == null ? '—' : `${fmtMib(host.memory_available_mib)} / ${fmtMib(host.memory_total_mib)} 可用`}</strong></div>${metadata.runtime_error ? `<div><span>运行时错误</span><strong class="status-text failed">${escapeHtml(metadata.runtime_error)}</strong></div>` : ''}${metadata.gpu_error ? `<div><span>GPU 采样错误</span><strong class="status-text failed">${escapeHtml(metadata.gpu_error)}</strong></div>` : ''}</div>`;
    return `<section class="section"><div class="section-head"><div><h2>${escapeHtml(node.node_id)}</h2><p>最近心跳 ${escapeHtml(fmtTime(node.observed_at))}</p></div>${tag(node.state)}</div><div class="section-body"><div class="detail-kv"><div><span>GPU 资源池</span><strong>${pools.length}</strong></div><div><span>工位</span><strong>${(node.workstations || []).length}</strong></div><div><span>占用工位</span><strong>${occupied}</strong></div><div><span>空闲工位</span><strong>${Math.max(0, (node.workstations || []).length - occupied)}</strong></div></div><h3 style="font-size:12px;margin:16px 0 8px">运行时状态</h3>${runtimeHtml}<details style="margin-top:12px"><summary class="text-link" style="cursor:pointer">原始运行时元数据</summary><pre style="white-space:pre-wrap;overflow-wrap:anywhere;max-height:300px;overflow:auto;background:#101b22;border:1px solid var(--line);padding:10px;border-radius:4px;font-size:10px">${escapeHtml(JSON.stringify(metadata, null, 2))}</pre></details><div class="table-scroll" style="margin-top:14px"><table><thead><tr><th>GPU</th><th>资源池</th><th>显存总量</th><th>显存可用</th><th>稳定</th><th>采样时间</th></tr></thead><tbody>${pools.map(pool => `<tr><td>${escapeHtml(pool.gpu_id)}</td><td>${escapeHtml(pool.resource_pool_id)}</td><td>${fmtMib(pool.memory_total_mib)}</td><td>${fmtMib(pool.memory_free_mib)}</td><td>${pool.memory_stable ? '是' : '否'}</td><td>${escapeHtml(fmtTime(pool.observed_at))}</td></tr>`).join('') || '<tr><td colspan="6" class="empty">暂无资源样本</td></tr>'}</tbody></table></div></div></section>`;
  }).join('') || '<section class="section"><div class="empty">暂无已登记仿真节点。请检查 63 端 sim_node 和到 211 的隧道。</div></section>';
}

async function refreshQuery(path) {
  // Bound status reads without imposing a deadline on task mutations.
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 12000);
  try {
    const result = await api(path, {signal: controller.signal});
    if (controller.signal.aborted) throw new Error('状态查询超时，请稍后重试');
    return result;
  } catch (error) {
    if (controller.signal.aborted) throw new Error('状态查询超时，请稍后重试');
    throw error;
  } finally {
    clearTimeout(timer);
  }
}

async function refreshAll(showMessage = false) {
  if (state.busy) return;
  state.busy = true;
  const previousPoolSnapshot = state.workstationPool;
  const scrollSnapshot = captureRefreshScroll();
  try {
    const activeView = document.querySelector('.view.active')?.id?.replace('view-', '') || 'overview';
    const needsResults = activeView === 'results' || activeView === 'episodes';
    const now = Date.now();
    const loadPolicies = refreshDue('policies', now);
    const loadPolicyResources = refreshDue('policyResources', now);
    const loadHealth = refreshDue('health', now);
    const loadResults = needsResults && refreshDue('results', now);
    const auxiliaryRequest = Promise.allSettled([
      loadPolicies ? refreshQuery('/policies') : Promise.resolve(null),
      loadPolicyResources ? refreshQuery('/policy-resources') : Promise.resolve(null),
      loadResults ? refreshQuery('/results?limit=500') : Promise.resolve(null),
      loadHealth ? refreshQuery('/health') : Promise.resolve(null),
    ]);
    const [nodesResult, workstationPoolResult, batchesResult] = await Promise.allSettled([
      refreshQuery('/nodes'), refreshQuery('/workstation-pool'), refreshQuery('/batches?limit=50'),
    ]);
    const errors = [];
    if (nodesResult.status === 'fulfilled') state.nodes = nodesResult.value.nodes || [];
    else errors.push(`节点: ${nodesResult.reason.message}`);
    if (activeView === 'batches') updateSuiteSupport();
    if (workstationPoolResult.status === 'fulfilled') {
      if (!savingPoolSize && state.workstationPool === previousPoolSnapshot) state.workstationPool = workstationPoolResult.value;
    } else errors.push(`工位池: ${workstationPoolResult.reason.message}`);
    if (batchesResult.status === 'fulfilled') {
      state.batches = (batchesResult.value.batches || [])
        .filter(batch => !state.optimisticDeletedBatches.has(batch.batch_id));
      state.batchDataFresh = true;
      state.batchDataError = '';
    } else {
      state.batchDataFresh = false;
      state.batchDataError = `批次列表暂不可用：${batchesResult.reason.message}`;
      errors.push(`批次: ${batchesResult.reason.message}`);
    }
    state.batches.sort(latestFirst);
    if (!state.batches.some(batch => batch.batch_id === state.selectedBatchId)) {
      state.selectedBatchId = state.batches.find(batch => ['running', 'queued', 'stopping'].includes(batch.state))?.batch_id || state.batches[0]?.batch_id || null;
    }
    state.batchStatuses = {};
    // Show scheduler data as soon as it arrives. Policy recovery, GPU sampling,
    // and result metrics must not keep the entire overview on its empty shell.
    if (activeView === 'overview') { renderMetrics(); renderProcesses(); renderBatches(); }
    if (activeView === 'batches') { renderWorkstationProfiles(); renderBatches(); }
    if (activeView === 'settings') renderNodes();
    const detailRequest = state.selectedBatchId ? Promise.allSettled([
      refreshQuery(`/batches/${encodeURIComponent(state.selectedBatchId)}`),
      refreshQuery(`/batches/${encodeURIComponent(state.selectedBatchId)}/status`),
      refreshQuery(`/batches/${encodeURIComponent(state.selectedBatchId)}/metrics`),
    ]) : Promise.resolve([]);
    const [[policiesResult, policyResourcesResult, resultsResult, healthResult],
      [detailResult, statusResult, metricsResult]] = await Promise.all([auxiliaryRequest, detailRequest]);
    if (policiesResult.status === 'fulfilled' && policiesResult.value) {
      state.policies = policiesResult.value.policies || [];
      state.refreshAt.policies = Date.now();
    } else if (policiesResult.status === 'rejected') errors.push(`策略: ${policiesResult.reason.message}`);
    if (policyResourcesResult.status === 'fulfilled' && policyResourcesResult.value) {
      state.policyGpuResources = policyResourcesResult.value.gpus || [];
      state.policyGpuError = policyResourcesResult.value.error || '';
      if (!policyResourcesResult.value.available && !state.policyGpuError) state.policyGpuError = '策略节点未返回 GPU 资源样本';
      state.refreshAt.policyResources = Date.now();
    } else if (policyResourcesResult.status === 'rejected') {
      state.policyGpuError = policyResourcesResult.reason.message;
    }
    if (needsResults && resultsResult.status === 'fulfilled' && resultsResult.value) {
      setResultIndex(resultsResult.value);
    } else if (needsResults && resultsResult.status === 'rejected') {
      errors.push(`结果: ${resultsResult.reason.message}`);
    }
    else if (Date.now() - state.resultsAt > 30000) refreshResultIndex();
    if (state.selectedBatchId) {
      const detail = detailResult?.status === 'fulfilled' ? detailResult.value : null;
      if (detailResult?.status === 'rejected') {
        const error = detailResult.reason;
        if (state.batchDataFresh) errors.push(`批次详情: ${error.message}`);
        else state.batchDataError = `批次详情暂不可用：${error.message}`;
      }
      if (detail) {
        const detailIndex = state.batches.findIndex(batch => batch.batch_id === detail.batch_id);
        if (detailIndex >= 0) state.batches[detailIndex] = detail;
        else state.batches.unshift(detail);
        state.batchDataFresh = true;
        state.batchDataError = '';
      }
      const status = statusResult?.status === 'fulfilled' ? statusResult.value : null;
      if (statusResult?.status === 'rejected') errors.push(`批次状态: ${statusResult.reason.message}`);
      if (status && state.batchDataFresh) state.batchStatuses[state.selectedBatchId] = status;
      const metrics = metricsResult?.status === 'fulfilled' ? metricsResult.value : null;
      if (metricsResult?.status === 'rejected') errors.push(`运行指标: ${metricsResult.reason.message}`);
      if (metrics) state.batchMetrics[state.selectedBatchId] = metrics;
    }
    if (activeView === 'overview') { renderMetrics(); renderProcesses(); renderBatches(); }
    if (activeView === 'policies') renderPolicyLists();
    if (activeView === 'batches') { renderWorkstationProfiles(); renderBatches(); }
    if (activeView === 'settings') renderNodes();
    if (activeView === 'results') renderResults();
    if (activeView === 'episodes') renderEpisodePage();
    if (healthResult.status === 'fulfilled' && healthResult.value) {
      state.apiHealth = healthResult.value;
      state.refreshAt.health = Date.now();
    }
    const health = state.apiHealth;
    const footer = document.querySelector('.rail-footer');
    if (footer) footer.innerHTML = `<span class="dot" style="background:${health?.status === 'ok' ? 'var(--green)' : 'var(--red)'}"></span> ${health?.status === 'ok' ? 'API 服务正常' : 'API 服务异常'}`;
    if (errors.length) toast(errors.join('；'), true);
    else if (showMessage) toast('状态已刷新');
  } catch (error) {
    toast(`刷新失败：${error.message}`, true);
    const footer = document.querySelector('.rail-footer');
    if (footer) footer.innerHTML = '<span class="dot" style="background:var(--red)"></span> API 服务不可达';
  } finally {
    state.busy = false;
    restoreRefreshScroll(scrollSnapshot);
    const shouldRefreshCurrentPage = refreshAfterCurrent && ['results', 'episodes'].includes(
      document.querySelector('.view.active')?.id?.replace('view-', ''),
    );
    refreshAfterCurrent = false;
    if (shouldRefreshCurrentPage) queueMicrotask(() => refreshAll());
  }
}

function captureRefreshScroll() {
  const selectors = ['.table-scroll', '.episode-tui-content', '.episode-record-list',
    '.episode-prompt-scroll', '.episode-code', '.episode-primitive pre',
    '.episode-tool-result pre', '.episode-long-text pre', '.episode-result-data'];
  const containers = [];
  for (const selector of selectors) {
    document.querySelectorAll(selector).forEach(element => {
      const style = getComputedStyle(element);
      const scrollable = /auto|scroll|overlay/.test(`${style.overflowX} ${style.overflowY}`);
      if (scrollable && (element.scrollHeight > element.clientHeight || element.scrollWidth > element.clientWidth)) {
        containers.push({element, top: element.scrollTop, left: element.scrollLeft});
      }
    });
  }
  return {x: window.scrollX, y: window.scrollY, containers, interactionAt: scrollInteractionAt,
    view: document.querySelector('.view.active')?.id};
}

function restoreRefreshScroll(snapshot) {
  if (!snapshot) return;
  requestAnimationFrame(() => requestAnimationFrame(() => {
    if (snapshot.interactionAt !== scrollInteractionAt || snapshot.view !== document.querySelector('.view.active')?.id) return;
    window.scrollTo(snapshot.x, snapshot.y);
    for (const position of snapshot.containers) {
      const element = position.element;
      if (!element?.isConnected) continue;
      element.scrollTop = position.top;
      element.scrollLeft = position.left;
    }
  }));
}

for (const eventName of ['wheel', 'touchstart', 'pointerdown', 'keydown']) {
  document.addEventListener(eventName, () => { scrollInteractionAt++; }, {capture: true, passive: true});
}

async function saveWorkstationProfile(form) {
  const name = form.elements.profile_name.value.trim();
  if (savingPoolSize) return;
  if (!name) { toast('请输入配置名称', true); form.elements.profile_name.focus(); return; }
  savingPoolSize = true;
  renderMetrics();
  renderProcesses();
  try {
    state.workstationPool = await post('/workstation-pool/profiles', {name});
    form.reset();
    toast(`已保存 GPU 配置「${name}」`);
  } catch (error) {
    toast(`GPU 配置保存失败：${error.message}`, true);
  } finally {
    savingPoolSize = false;
    renderMetrics();
    renderProcesses();
  }
}

async function submitBatch(button) {
  const form = document.getElementById('batch-form');
  if (!form.reportValidity()) return;
  if (!state.taskCatalogLoaded) { toast('请等待所选 Benchmark 的任务目录加载完成', true); return; }
  const scope = form.querySelector('[name="task-scope"]').value;
  const seed = Number(form.querySelector('#evaluation-seed').value);
  const rows = [...form.querySelectorAll('[data-slot="task-rows"] .task-item')];
  let taskPlan;
  if (!Number.isInteger(seed) || seed < 0 || seed > 2) {
    toast('请选择可用的评测 Seed', true); return;
  }
  if (scope !== 'selected') {
    try {
      const count = scope === 'non-open-sample' || scope === 'all-tasks' ? form.querySelector('#sample-count').valueAsNumber : null;
      taskPlan = buildScopeLayoutPlan(scope, seed, count, form.querySelector('#include-random').checked);
    } catch (error) {
      toast(error.message, true);
      return;
    }
  } else {
    if (!rows.length) { toast('请至少添加一个任务', true); return; }
    taskPlan = [];
    try {
      for (const row of rows) {
        taskPlan.push(...buildLayoutPlan(taskLayoutSelection(row)));
        if (taskPlan.length > 10000) throw new Error('任务总数上限为 10000');
      }
    } catch (error) {
      toast(error.message, true);
      return;
    }
  }
  if (taskPlan.some(plan => !plan.task_name || plan.seed !== seed || !Number.isInteger(plan.repeat_count) || plan.repeat_count < 1)) {
    toast('请检查任务名称、评测 Seed 和布局计划', true); return;
  }
  if (taskPlan.reduce((sum, plan) => sum + plan.repeat_count, 0) > 10000) {
    toast('任务总数上限为 10000', true); return;
  }
  const payload = {
    ...selectedBenchmark(),
    name: document.getElementById('batch-name').value.trim(),
    allocation_mode: 'auto',
    gpu_safety_reserve_mib: Number(document.getElementById('reserve').value),
    ...(scope === 'non-open' ? {preset: 'agent_full', seed} : {task_plan: taskPlan}),
  };
  const profile = form.querySelector('#batch-workstation-profile').value;
  if (profile) payload.workstation_profile_name = profile;
  button.disabled = true;
  try {
    const batch = await post('/batches', payload);
    state.selectedBatchId = batch.batch_id;
    toast('批次已创建，请在运行总览选择策略服务后启动');
    await refreshAll();
    showView('batches');
  } catch (error) {
    toast(`批次操作失败：${error.message}`, true);
    await refreshAll();
  } finally { button.disabled = false; }
}

function parseLayoutIds(value) {
  if (!value.trim()) return [];
  const ids = new Set();
  for (const part of value.trim().split(/[,，]/)) {
    const match = /^(\d+)(?:\s*[-–]\s*(\d+))?$/.exec(part.trim());
    if (!match) throw new Error('布局请输入非负整数或范围，如 0–4 或 0,2,4');
    const start = Number(match[1]);
    const end = Number(match[2] ?? match[1]);
    if (!Number.isSafeInteger(end) || start > end || end - start + 1 + ids.size > 10000) {
      throw new Error('布局范围无效或超过 10000 个');
    }
    for (let id = start; id <= end; id++) {
      if (ids.has(id)) throw new Error('布局编号重复');
      ids.add(id);
    }
  }
  return [...ids];
}

document.addEventListener('click', async event => {
  const summary = event.target.closest('[data-official-summary]');
  if (summary) {
    const id = summary.dataset.officialSummary;
    summary.disabled = true;
    try {
      const response = await fetch(`/api/batches/${encodeURIComponent(id)}/official-summary.zip`);
      if (!response.ok) {
        const payload = await response.json().catch(() => ({}));
        throw new Error(payload.error?.message || `HTTP ${response.status}`);
      }
      const url = URL.createObjectURL(await response.blob());
      const link = document.createElement('a');
      link.href = url;
      link.download = `${id}-official-summary.zip`;
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 30000);
    } catch (error) { toast(`导出失败：${error.message}`, true); }
    finally { summary.disabled = false; }
    return;
  }
  if (event.target.closest('[data-action="add-task"]')) {
    const slot = document.querySelector('#batch-form [data-slot="task-rows"]');
    if (slot) {
      slot.insertAdjacentHTML('beforeend', taskRow());
      const row = slot.lastElementChild;
      updateTaskLayouts(row);
      row.querySelector('[name="task_name"]')?.focus();
    }
    return;
  }
  if (event.target.closest('[data-action="remove-task"]')) {
    const rows = document.querySelectorAll('#batch-form [data-slot="task-rows"] .task-item');
    if (rows.length > 1) event.target.closest('.task-item')?.remove();
    else toast('至少保留一个任务');
    return;
  }
  const framePlay = event.target.closest('[data-frame-play]');
  if (framePlay) {
    const player = framePlay.closest('[data-frame-player]');
    if (activeEpisodeFramePlayer?.element === player) pauseEpisodeVideos();
    else playEpisodeFrames(player);
    return;
  }
  const poolAdjust = event.target.closest('[data-pool-adjust]');
  if (poolAdjust) {
    if (savingPoolSize) return;
    const poolId = poolAdjust.closest('.pool-stepper').dataset.poolId;
    if (!poolId && state.batches.some(batch => ['queued', 'running', 'stopping'].includes(batch.state))) {
      toast('批次运行期间不能调整工位池数量', true);
      return;
    }
    const current = poolId ? state.workstationPool.pool_sizes?.[poolId] : state.workstationPool.configured;
    if (current == null) return;
    const adjustment = poolAdjust.dataset.poolAdjust;
    const requestedSize = adjustment === 'default' ? null : Math.max(poolId ? 0 : 1, Math.min(30, current + Number(adjustment)));
    if (requestedSize === current) return;
    const body = {size: requestedSize};
    if (poolId) body.resource_pool_id = poolId;
    savingPoolSize = true;
    renderMetrics();
    renderProcesses();
    try {
      state.workstationPool = await post('/workstation-pool', body);
    } catch (error) {
      toast(`工位池配置更新失败：${error.message}`, true);
    } finally {
      savingPoolSize = false;
      renderMetrics();
      renderProcesses();
    }
    return;
  }
  const replayImage = event.target.closest('[data-replay-image]');
  if (replayImage) {
    const dialog = document.getElementById('episode-image-dialog');
    const image = dialog?.querySelector('img');
    if (dialog && image) {
      image.src = replayImage.currentSrc || replayImage.src;
      image.alt = replayImage.alt || '放大图片预览';
      dialog.showModal();
    }
    return;
  }
  const imageDialog = document.getElementById('episode-image-dialog');
  if (imageDialog && event.target === imageDialog) {
    imageDialog.close();
    return;
  }
  const pageButton = event.target.closest('[data-results-page]');
  if (pageButton && !pageButton.disabled) {
    state.resultsPage = Number(pageButton.dataset.resultsPage);
    renderResults();
    return;
  }
  const currentItemsPage = event.target.closest('[data-current-items-page]');
  if (currentItemsPage && !currentItemsPage.disabled) {
    state.currentItemsPage = Math.max(1, state.currentItemsPage + Number(currentItemsPage.dataset.currentItemsPage));
    renderBatches();
    return;
  }
  const view = event.target.closest('[data-view]');
  if (view) return showView(view.dataset.view);
  const go = event.target.closest('[data-go]');
  if (go) return showView(go.dataset.go);
  const episodeTask = event.target.closest('[data-episode-task]');
  if (episodeTask) {
    resetEpisodeSelection(episodeTask.dataset.episodeBatch || null);
    state.selectedEpisodeTask = episodeTask.dataset.episodeTask || '';
    const first = episodeTaskRecords()[0];
    if (first) openEpisode(episodeKey(first));
    else {
      state.selectedEpisodeKey = null;
      state.selectedEpisodeData = null;
      state.selectedEpisodeReplay = null;
      showView('episodes');
      episodeRoute({replace: true});
      renderEpisodePage();
    }
    return;
  }
  const liveRun = event.target.closest('[data-live-run]');
  if (liveRun) {
    openLiveEpisode(state.selectedEpisodeBatchId, liveRun.dataset.liveRun);
    return;
  }
  const episodeOpen = event.target.closest('[data-episode-open]');
  if (episodeOpen) {
    openEpisode(episodeOpen.dataset.episodeOpen);
    return;
  }
  const episodeRetry = event.target.closest('[data-episode-retry]');
  if (episodeRetry) return openEpisode(episodeRetry.dataset.episodeRetry, false);
  const episodePage = event.target.closest('[data-episode-page]');
  if (episodePage && !episodePage.disabled) {
    const records = episodeTaskRecords();
    const pageCount = Math.max(1, Math.ceil(records.length / 10));
    state.episodePage = Math.max(1, Math.min(pageCount, state.episodePage + Number(episodePage.dataset.episodePage)));
    renderEpisodePicker();
    return;
  }
  const deleteEpisode = event.target.closest('[data-delete-episode]');
  if (deleteEpisode) {
    const [batchId, resultId] = deleteEpisode.dataset.deleteEpisode.split('/', 2);
    showEpisodeDeleteDialog('episode', batchId, resultId);
    return;
  }
  const deleteBatch = event.target.closest('[data-delete-batch-open]');
  if (deleteBatch) {
    if (state.selectedEpisodeBatchId) showEpisodeDeleteDialog('batch', state.selectedEpisodeBatchId);
    return;
  }
  if (event.target.closest('[data-delete-cancel]')) {
    document.getElementById('episode-delete-dialog')?.close();
    return;
  }
  const deleteConfirm = event.target.closest('[data-delete-confirm]');
  if (deleteConfirm) {
    confirmEpisodeDelete();
    return;
  }
  if (event.target.closest('[data-refresh]') || event.target.closest('#refresh')) return refreshAll(true);
  const action = event.target.closest('[data-action]');
  if (action?.dataset.action === 'clear-records') {
    const confirmed = window.confirm('清理将删除 RoboDojoGo 创建的批次、结果和关联视频；demo_web_batch 的历史记录会保留。确认清理吗？');
    if (!confirmed) return;
    action.disabled = true;
    try {
      const response = await post('/records/clear', {confirm: true});
      state.selectedBatchId = null;
      state.batchStatuses = {};
      toast(`已清理 ${response.cleared?.batches || 0} 个批次及 ${response.cleared?.result_directories || 0} 组结果`);
      await refreshAll();
    } catch (error) { toast(`清理失败：${error.message}`, true); }
    finally { action.disabled = false; }
    return;
  }
  if (action?.dataset.action === 'policy-onboarding') return showPolicyPrompt();
  if (action?.dataset.action === 'refresh-policy-catalog') return refreshPolicyCatalog(true);
  const register = event.target.closest('[data-register-policy]');
  if (register) {
    register.disabled = true;
    try { await registerPolicyCandidate(register.dataset.registerPolicy); }
    catch (error) { toast(`策略登记失败：${error.message}`, true); }
    finally { register.disabled = false; }
    return;
  }
  const copyPrompt = event.target.closest('[data-copy-policy-prompt]');
  if (copyPrompt) {
    const candidate = state.policyCatalog.find(item => item.policy_id === copyPrompt.dataset.copyPolicyPrompt);
    showPolicyPrompt(candidate);
    return;
  }
  const batchButton = event.target.closest('[data-batch]');
  if (batchButton) { state.selectedBatchId = batchButton.dataset.batch; renderBatches(); return; }
  const batchOpen = event.target.closest('[data-batch-open]');
  if (batchOpen) {
    state.selectedBatchId = batchOpen.dataset.batchOpen;
    showView('overview');
    await refreshAll();
    return;
  }
  const policyButton = event.target.closest('[data-policy]');
  if (policyButton) { state.selectedPolicyId = policyButton.dataset.policy; renderPolicyDetail(); return; }
  const startChoice = event.target.closest('[data-start-choice]');
  if (startChoice) {
    const dialog = startChoice.closest('dialog');
    const choice = startChoice.dataset.startChoice;
    const batchId = dialog?.dataset.batchId;
    dialog?.close();
    if (choice === 'cancel' || !batchId) return;
    if (choice === 'restart') {
      showBatchRestartChoice(batchId);
      return;
    }
    try {
      await post(`/batches/${encodeURIComponent(batchId)}/${choice}`);
      toast(choice === 'resume' ? '已继续运行未完成任务' : '已重新排队全部任务');
      await syncBatchDetail(batchId).catch(() => null);
      await refreshAll();
    } catch (error) {
      const current = await syncBatchDetail(batchId).catch(() => null);
      if (current && batchActionConfirmed(current, choice)) toast('操作响应异常，但已核实批次状态并同步记录');
      else toast(`批次操作未能确认：${error.message}；正在等待状态同步`, true);
      await refreshAll();
    }
    return;
  }
  const restartChoice = event.target.closest('[data-restart-choice]');
  if (restartChoice) {
    const dialog = restartChoice.closest('dialog');
    const choice = restartChoice.dataset.restartChoice;
    const batchId = dialog?.dataset.batchId;
    dialog?.close();
    if (!batchId || choice === 'cancel') return;
    await restartBatch(batchId, choice === 'overwrite');
    return;
  }
  const batchAction = event.target.closest('[data-batch-action]');
  if (batchAction) {
    const batch = state.batches.find(item => item.batch_id === batchAction.dataset.batchId);
    if (batchAction.dataset.batchAction === 'start' && batch && batchRunStatus(batch) === 'stopped') {
      showBatchStartChoice(batch.batch_id);
      return;
    }
    if (batchAction.dataset.batchAction === 'restart') {
      showBatchRestartChoice(batchAction.dataset.batchId);
      return;
    }
    const actionName = batchAction.dataset.batchAction;
    const originalLabel = batchAction.textContent;
    batchAction.disabled = true;
    batchAction.textContent = '提交中…';
    try {
      const policySelect = document.getElementById('current-policy-select');
      const body = batchAction.dataset.batchAction === 'start' && batch && !batch.policy_id && policySelect?.value
        ? {policy_id: policySelect.value} : {};
      if (batchAction.dataset.batchAction === 'start' && batch && !batch.policy_id && !body.policy_id) {
        throw new Error('请选择已通过检查的策略服务');
      }
      await post(`/batches/${encodeURIComponent(batchAction.dataset.batchId)}/${actionName}`, body);
      toast(actionName === 'stop' ? '批次正在停止' : actionName === 'restart' ? '已重新排队全部任务' : '批次已启动');
      await syncBatchDetail(batchAction.dataset.batchId).catch(() => null);
      await refreshAll();
    } catch (error) {
      const current = await syncBatchDetail(batchAction.dataset.batchId).catch(() => null);
      if (current && batchActionConfirmed(current, actionName)) toast('操作响应异常，但已核实批次状态并同步记录');
      else toast(`批次操作未能确认：${error.message}；正在等待状态同步`, true);
      await refreshAll();
    } finally {
      batchAction.disabled = false;
      batchAction.textContent = originalLabel;
    }
    return;
  }
  const retry = event.target.closest('[data-retry]');
  if (retry) {
    retry.disabled = true;
    try { await post(`/batches/${encodeURIComponent(retry.dataset.batchId)}/items/${encodeURIComponent(retry.dataset.retry)}/retry`); toast('任务已提交重试'); await syncBatchDetail(retry.dataset.batchId).catch(() => null); await refreshAll(); }
    catch (error) { toast(`重试失败：${error.message}`, true); }
  }
});

document.addEventListener('toggle', event => {
  const primitive = event.target;
  if (primitive.matches?.('details.episode-steps-fold') && !primitive.open) {
    if (activeEpisodeFramePlayer?.element.closest('.episode-steps-fold') === primitive) pauseEpisodeVideos();
    return;
  }
  if (!primitive.matches?.('details.episode-primitive')) return;
  const player = primitive.querySelector('[data-frame-player]');
  if (!player) return;
  if (!primitive.open) {
    if (activeEpisodeFramePlayer?.element === player) pauseEpisodeVideos();
    if (player.dataset.frameInitialized === 'loading') {
      player.dataset.frameRequest = String(Number(player.dataset.frameRequest || 0) + 1);
      player.dataset.frameInitialized = 'false';
    }
    return;
  }
  if (player.dataset.frameInitialized === 'false') loadEpisodeFrames(player);
}, true);

document.addEventListener('input', event => {
  if (event.target.id === 'sample-count') { syncTaskPlanMode(); return; }
  if (event.target.form?.id === 'save-workstation-profile') { renderWorkstationProfiles(); return; }
  const row = event.target.closest('.task-item');
  if (row) { updateTaskLayouts(row); return; }
  if (!event.target.matches('[data-frame-seek]')) return;
  const player = event.target.closest('[data-frame-player]');
  updateEpisodeFrame(player, event.target.value);
  const camera = player?.querySelector('[data-frame-camera]')?.value;
  const frames = state.episodeFramePlayers.get(player?.dataset.framePlayer)?.[camera];
  if (frames) preloadEpisodeFrames(player, frames, Number(event.target.value));
});

document.addEventListener('submit', event => {
  if (event.target.id === 'save-workstation-profile') {
    event.preventDefault();
    saveWorkstationProfile(event.target);
    return;
  }
  if (event.target.id !== 'batch-form') return;
  event.preventDefault();
  const button = event.submitter || event.target.querySelector('[data-submit-mode="create"]');
  submitBatch(button);
});
document.addEventListener('change', event => {
  if (event.target.id === 'benchmark-select') {
    changeBenchmark(event.target.value);
    const params = new URLSearchParams({view: 'batches', benchmark: event.target.value});
    history.replaceState({view: 'batches'}, '', `#${params}`);
    refreshTaskCatalog();
    return;
  }
  if (event.target.matches('.task-item select')) updateTaskLayouts(event.target.closest('.task-item'));
  if (event.target.matches('[data-frame-camera]')) {
    const player = event.target.closest('[data-frame-player]');
    if (activeEpisodeFramePlayer?.element === player) pauseEpisodeVideos();
    const seek = player?.querySelector('[data-frame-seek]');
    const index = Math.min(Number(seek?.value || 0), Number(seek?.max || 0));
    updateEpisodeFrame(player, index);
    const frames = state.episodeFramePlayers.get(player?.dataset.framePlayer)?.[event.target.value];
    if (frames) preloadEpisodeFrames(player, frames, index);
    return;
  }
  if (event.target.matches('[name="task-scope"], #evaluation-seed, #include-random')) syncTaskPlanMode();
  if (event.target.matches('[data-filter]')) {
    state.resultsPage = 1;
    renderResults();
  }
  if (event.target.id === 'episode-batch') {
    resetEpisodeSelection(event.target.value || null);
    const first = !episodeBatchIsActive() && episodeRecords()[0];
    if (first) {
      state.selectedEpisodeTask = first.task_name || '';
      openEpisode(episodeKey(first));
    }
    else {
      episodeRoute();
      renderEpisodePage();
    }
  }
  if (event.target.id === 'episode-task') {
    if (liveEpisode) resetEpisodeSelection(state.selectedEpisodeBatchId);
    state.selectedEpisodeTask = event.target.value || '';
    state.episodePage = 1;
    const first = (state.selectedEpisodeTask || !episodeBatchIsActive()) && episodeTaskRecords()[0];
    if (first) openEpisode(episodeKey(first));
    else {
      state.episodeRequest?.abort();
      state.selectedEpisodeKey = null;
      state.selectedEpisodeData = null;
      state.selectedEpisodeReplay = null;
      state.episodeLoading = false;
      state.episodeError = '';
      episodeRoute();
      renderEpisodePage();
    }
    return;
  }
  if (event.target.id === 'current-policy-select') state.selectedPolicyId = event.target.value || null;
  if (event.target.matches('[data-slot="batch-selector"], [data-slot="current-batch-selector"]')) {
    state.selectedBatchId = event.target.value || null;
    state.currentItemsPage = 1;
    refreshAll();
  }
});

window.addEventListener('popstate', restoreViewFromLocation);

renderShell();
document.getElementById('sheet-close')?.addEventListener('click', () => {
  const sheet = document.getElementById('sheet');
  sheet.classList.remove('open');
  sheet.setAttribute('aria-hidden', 'true');
});
document.getElementById('sheet')?.addEventListener('click', event => {
  if (event.target.id === 'sheet') {
    event.currentTarget.classList.remove('open');
    event.currentTarget.setAttribute('aria-hidden', 'true');
  }
});
restoreViewFromLocation();
refreshAll();
setInterval(() => {
  if (document.hidden) return;
  if (document.getElementById('view-episodes').classList.contains('active') &&
      new URLSearchParams(location.hash.slice(1)).get('source') !== 'archive') refreshEpisodeLive();
  refreshAll();
}, 5000);
document.addEventListener('visibilitychange', () => {
  if (!document.hidden) refreshAll();
});
