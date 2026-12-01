const snapshotApi = '/api/command-snapshots';
const snapshotForm = document.getElementById('snapshot-search');
const snapshotPanel = document.getElementById('episode-snapshots');
const cachedCommandLists = new Map();
let inventory = null;
let historyCache = null;
const continuationSelections = new Map();
const submittingContinuations = new Set();

function continuationPicker(record) {
  const task = record.task;
  if (!continuationSelections.has(task)) continuationSelections.set(task, new Map());
  const selected = continuationSelections.get(task);
  const panel = snapshotElement('section', '');
  panel.className = 'snapshot-continuation';
  function render() {
    const pending = submittingContinuations.has(task);
    const toggle = snapshotElement('button', selected.has(record.job) ? '移出续跑批次' : '加入续跑批次');
    toggle.type = 'button';
    toggle.className = 'button secondary';
    toggle.disabled = pending || !record.modes.includes('replay');
    if (!record.modes.includes('replay')) toggle.title = '续跑需要原运行的完整动作记录';
    toggle.onclick = () => {
      if (selected.has(record.job)) selected.delete(record.job);
      else selected.set(record.job, record);
      render();
    };
    panel.replaceChildren(toggle);
    if (!selected.size) return;
    panel.append(snapshotElement('p', task + ' · 已选 ' + selected.size + ' 个快照'));
    const list = document.createElement('ul');
    for (const [id, row] of selected) {
      const item = snapshotElement('li', 'Seed ' + row.seed + ' · 布局 ' + row.layout + ' · ' + row.run
        + ' · 指令 ' + row.cell + '（第 ' + row.command.end_step + ' 步） ');
      const remove = snapshotElement('button', '移除');
      remove.type = 'button';
      remove.className = 'text-link';
      remove.disabled = pending;
      remove.onclick = () => { selected.delete(id); render(); };
      item.append(remove);
      list.append(item);
    }
    const create = snapshotElement('button', '创建批次并选择策略');
    create.type = 'button';
    create.className = 'button';
    create.disabled = pending;
    create.onclick = async () => {
      if (submittingContinuations.has(task)) return;
      submittingContinuations.add(task);
      render();
      try {
        const created = await snapshotRequest('/batches', {jobs: Array.from(selected.keys())});
        selected.clear();
        state.selectedBatchId = created.batch_id;
        await refreshAll();
        showView('overview');
      } catch (error) {
        toast(error.message, true);
      } finally {
        submittingContinuations.delete(task);
        render();
      }
    };
    panel.append(list, create);
  }
  render();
  return panel;
}
function savedCommandJobs() {
  if (!historyCache || Date.now() - historyCache.at > 20000) {
    historyCache = {at: Date.now(), response: snapshotRequest('/history').then(data => data.jobs)};
  }
  return historyCache.response;
}

let snapshotLocation = '';
let snapshotQuery = 0;
let updateSavedCommands = null;

function snapshotKey() {
  const {source, batch, run} = snapshotPanel.dataset;
  return JSON.stringify([source, batch, run, location.hash]);
}

function replaceSnapshotParams(params) {
  history.replaceState({}, '', '#' + params);
  snapshotLocation = snapshotKey();
}

function runCommandList(batch, run) {
  const key = batch + '/' + run;
  const cached = cachedCommandLists.get(key);
  if (cached && Date.now() - cached.at < 45000) return cached.response;
  const response = snapshotRequest('/results/' + encodeURIComponent(batch) + '/' + encodeURIComponent(run));
  cachedCommandLists.set(key, {at:Date.now(), response});
  if (cachedCommandLists.size > 128) cachedCommandLists.delete(cachedCommandLists.keys().next().value);
  response.catch(() => cachedCommandLists.delete(key));
  return response;
}

function updateCommandBadges(list) {
  for (const badge of list.querySelectorAll('[data-snapshot-badge]')) {
    if (Date.now() - Number(badge.dataset.checked || 0) < 45000) continue;
    badge.dataset.checked = Date.now();
    const [batch, run] = badge.dataset.snapshotBadge.split('/');
    Promise.all([runCommandList(batch, run), savedCommandJobs().catch(() => [])]).then(([data, jobs]) => {
      const saved = new Set(jobs.filter(job => job.batch === batch && job.run === (data.simulation_run_id || run) && job.status === 'completed').map(job => job.cell));
      const replayable = data.commands.filter(command => !command.archive_only).length;
      badge.textContent = replayable ? '可回放 · ' + replayable + ' 条命令' : saved.size ? '已归档'
        : data.reason?.includes('缺少 actions.json') ? '无动作快照' : '暂无可回放命令';
      if (saved.size) badge.textContent += ' · 已保存 ' + saved.size + ' 个快照';
      badge.title = data.reason || badge.textContent;
    }).catch(() => { badge.textContent = '快照状态读取失败'; });
  }
}

function mountCommandSnapshots(parent, source, batch = '', run = '') {
  if (snapshotPanel.parentElement !== parent) parent.append(snapshotPanel);
  snapshotPanel.hidden = false;
  snapshotPanel.dataset.source = source;
  snapshotPanel.dataset.batch = batch;
  snapshotPanel.dataset.run = run;
  snapshotForm.hidden = source !== 'archive';
  snapshotPanel.querySelector('details').hidden = source !== 'archive';
  const key = snapshotKey();
  if (source === 'run' && key === snapshotLocation) return;
  snapshotLocation = key;
  openCommandSnapshots();
}

function setChoices(select, values, wanted) {
  select.replaceChildren(...values.map(value => new Option(String(value), String(value))));
  if (values.some(value => String(value) === String(wanted))) select.value = wanted;
}

function archiveChoices(records, task, seed, layout) {
  setChoices(snapshotForm.elements.task, [...new Set(records.map(row => row.task))], task);
  const byTask = records.filter(row => row.task === snapshotForm.elements.task.value);
  setChoices(snapshotForm.elements.seed, [...new Set(byTask.map(row => row.seed))], seed);
  const bySeed = byTask.filter(row => String(row.seed) === snapshotForm.elements.seed.value);
  setChoices(snapshotForm.elements.layout, [...new Set(bySeed.map(row => row.layout))], layout);
}

snapshotForm.addEventListener('change', () => {
  if (inventory) archiveChoices(inventory, snapshotForm.elements.task.value, snapshotForm.elements.seed.value, snapshotForm.elements.layout.value);
  snapshotForm.requestSubmit();
});

let observedJob = null;

async function snapshotRequest(path, body) {
  const response = await fetch(snapshotApi + path, body ? {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)
  } : {});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error?.message || '读取快照失败');
  return data;
}

function snapshotElement(tag, text) {
  const element = document.createElement(tag);
  element.textContent = text;
  return element;
}

async function observeSnapshot(job, archived = false) {
  observedJob = job;
  const output = document.getElementById('snapshot-job');
  document.getElementById('snapshot-output').hidden = false;
  output.textContent = '正在读取仿真状态…';
  try {
    while (observedJob === job) {
      const data = await snapshotRequest((archived ? '/archive/' : '/jobs/') + job);
      if (observedJob !== job) return;
      if (data.status === 'failed') throw new Error(data.error);
      const stopped = {paused: '已暂停', stopping: '正在停止', stopped: '已停止', cancelled: '已取消', interrupted: '已中断'};
      if (stopped[data.status]) {
        output.textContent = '恢复批次' + stopped[data.status];
        return;
      }
      if (data.status === 'completed') {
        historyCache = null;
        const method = {capture: '原运行指令结束状态', physical: '恢复物理状态', verified_action_replay: '回放并校对物理状态', action_replay: '按记录步数回放'}[data.report.method];
        output.replaceChildren(snapshotElement('strong', (data.source === 'legacy' ? '历史重建快照 · ' : data.archived ? '已归档 · ' : '') + (method || data.report.method)));
        output.append(snapshotElement('p', '命令结束于第 ' + data.report.action_step + ' 个动作，物理时钟 ' + data.report.physics_step + ' 步。'));
        const gallery = snapshotElement('div', '');
        gallery.className = 'snapshot-cameras';
        output.append(gallery);
        const cameras = {cam_head: '头部相机', cam_left_wrist: '左腕相机', cam_right_wrist: '右腕相机'};
        for (const [name, label] of Object.entries(cameras)) {
          const figure = document.createElement('figure');
          const encoded = data.images?.[name];
          if (encoded) {
            const image = document.createElement('img');
            image.alt = label;
            image.src = 'data:image/jpeg;base64,' + encoded;
            figure.append(image);
          } else {
            figure.append(snapshotElement('span', '该视角未保存'));
          }
          figure.append(snapshotElement('figcaption', label));
          gallery.append(figure);
        }
        const link = snapshotElement('a', '下载命令结束时的状态 JSON');
        link.href = snapshotApi + (data.archived ? '/archive/' : '/jobs/') + job + '/state';
        link.download = 'command-' + job + '.json';
        output.append(link);
        if ((data.archived || data.report.method !== 'physical') && data.modes?.includes('physical')) {
          output.append(commandButton('physical', {saved_job: job}));
        } else if (data.archived && data.modes?.includes('replay')) {
          output.append(commandButton('replay', {saved_job: job}));
        }
        if (snapshotPanel.dataset.source === 'run') {
          const jobs = await savedCommandJobs().catch(() => []);
          if (observedJob === job) {
            updateSavedCommands?.(jobs);
            const list = document.querySelector('[data-slot="episode-record-list"]');
            if (list) {
              for (const badge of list.querySelectorAll('[data-snapshot-badge]')) badge.dataset.checked = '0';
              updateCommandBadges(list);
            }
          }
        }
        return;
      }
      output.textContent = data.status === 'queued' ? '已进入任务队列，等待调度分配空闲工位'
        : '调度已分配 ' + [data.gpu_id, data.workstation_id].filter(Boolean).join(' · ') + '，正在重建场景…';
      await new Promise(resolve => setTimeout(resolve, 2500));
    }
  } catch (error) { if (observedJob === job) output.textContent = error.message; }
}

function savedCommandButton(record, selection = String(record.cell)) {
  const button = snapshotElement('button', '查看已保存快照');
  button.className = 'button';
  button.dataset.savedCommand = record.job;
  button.onclick = () => {
    const params = new URLSearchParams(location.hash.slice(1));
    params.set('job', record.job);
    params.set('command', selection);
    replaceSnapshotParams(params);
    observeSnapshot(record.job, true);
  };
  return button;
}

function commandButton(mode, body) {
  const button = snapshotElement('button', mode === 'physical' ? '恢复物理状态' : '回放至命令结束');
  button.type = 'button';
  button.className = 'button';
  button.onclick = async () => {
    button.disabled = true;
    const query = snapshotQuery;
    const stillSelected = () => query === snapshotQuery && button.isConnected && button.closest('.view.active');
    try {
      const {job} = await snapshotRequest('/scheduled-jobs', {...body, mode});
      historyCache = null;
      if (!stillSelected()) return;
      const params = new URLSearchParams(location.hash.slice(1));
      params.set('job', job);
      const command = document.getElementById('snapshot-command');
      if (command && !body.snapshot) params.set('command', command.value);
      replaceSnapshotParams(params);
      await observeSnapshot(job);
    } catch (error) {
      if (!stillSelected()) return;
      document.getElementById('snapshot-output').hidden = false;
      document.getElementById('snapshot-job').textContent = error.message;
    } finally { button.disabled = false; }
  };
  return button;
}

async function openCommandSnapshots() {
  const query = ++snapshotQuery;
  const params = new URLSearchParams(location.hash.slice(1));
  const target = document.getElementById('snapshot-records');
  observedJob = null;
  updateSavedCommands = null;
  document.getElementById('snapshot-output').hidden = true;
  const {batch, run, source} = snapshotPanel.dataset;
  target.textContent = '正在读取命令记录…';
  try {
    let data;
    if (source === 'run') {
      data = await runCommandList(batch, run);
    } else {
      const poolLink = params.get('library') === 'pool' || params.get('command')?.includes('/');
      if (params.has('library') || poolLink) {
        params.delete('library');
        if (poolLink) {
          params.delete('command');
          params.delete('job');
        }
        replaceSnapshotParams(params);
      }
      inventory = null;
      const records = (await snapshotRequest('/history')).jobs;
      if (snapshotQuery !== query) return;
      inventory = records;
      const linked = records.find(r => r.job === params.get('command') || r.job === params.get('job') || r.aliases?.includes(params.get('job')));
      archiveChoices(records, params.get('task') || linked?.task, params.get('seed') ?? linked?.seed, params.get('layout') ?? linked?.layout);
      if (!inventory.length) {
        target.textContent = '总台还没有已归档的指令快照。';
        return;
      }
      const {task, seed, layout} = snapshotForm.elements;
      const rows = records.filter(r => r.task === task.value && String(r.seed) === seed.value && String(r.layout) === layout.value)
        .map(record => ({command: record.command, record, run: record.run, modes: record.modes}));
      rows.sort((a, b) => Number(b.record.source === 'capture') - Number(a.record.source === 'capture') || b.run.localeCompare(a.run));
      data = {rows};
    }
    if (snapshotQuery !== query) return;
    const saved = source === 'run' ? await savedCommandJobs().catch(() => []) : [];
    if (snapshotQuery !== query) return;
    if (data.capture_pending) {
      setTimeout(() => {
        if (snapshotQuery === query && snapshotPanel.closest('.view.active') && !observedJob) {
          cachedCommandLists.delete(batch + '/' + run);
          historyCache = null;
          openCommandSnapshots();
        }
      }, 6000);
    }
    const allRows = data.rows || (data.commands || []).map(command => ({command, modes: command.archive_only ? [] : ['replay'], run}));
    if (!allRows.length) {
      target.textContent = data.capture_pending ? '已收到仿真状态，正在与策略指令步数对齐。' : data.reason || '此任务、Seed 和布局没有指令记录。';
      return;
    }
    const select = document.createElement('select');
    select.id = 'snapshot-command';
    const label = snapshotElement('label', '选择指令');
    label.htmlFor = select.id;
    const group = document.createElement('div');
    group.className = 'snapshot-actions';
    target.replaceChildren(label, select, group);
    if (data.capture_pending) target.append(snapshotElement('small', '正在归档本次运行的指令快照…'));
    const linkedJob = params.get('job');
    const archiveRun = data.simulation_run_id || run;
    const linkedRecord = saved.find(item => item.batch === batch && item.run === archiveRun &&
      (item.job === linkedJob || item.aliases?.includes(linkedJob))) || allRows.find(row => row.record &&
        (row.record.job === linkedJob || row.record.aliases?.includes(linkedJob)))?.record;
    const wanted = params.get('command') || (source === 'archive' ? linkedRecord?.job : String(linkedRecord?.cell ?? ''));
    let rows = allRows;
    const savedByCell = new Map();
    function fillCommands(selectedCommand) {
      select.replaceChildren();
      for (const row of rows) {
        const {cell, start_step, end_step} = row.command;
        const title = '指令 ' + cell + ' · 第 ' + start_step + ' → ' + end_step + ' 步';
        const option = new Option(title, row.record?.job || String(cell));
        option.dataset.title = title;
        select.add(option);
        if (option.value === selectedCommand) select.value = selectedCommand;
      }
    }
    if (source === 'archive') {
      const runs = new Map();
      for (const row of allRows) {
        const key = row.record.batch + '/' + row.run;
        if (!runs.has(key)) runs.set(key, []);
        runs.get(key).push(row);
      }
      const runSelect = document.createElement('select');
      runSelect.id = 'snapshot-archive-run';
      const runLabel = snapshotElement('label', '选择运行（' + runs.size + ' 次）');
      runLabel.htmlFor = runSelect.id;
      target.prepend(runLabel, runSelect);
      const names = new Set();
      const duplicates = new Set();
      for (const records of runs.values()) {
        const name = records[0].run;
        if (names.has(name)) duplicates.add(name);
        names.add(name);
      }
      for (const [key, records] of runs) {
        records.sort((a, b) => a.command.cell - b.command.cell);
        const name = records[0].run;
        const origin = records[0].record?.source;
        const label = origin === 'capture' ? ' · 原运行采集' : origin === 'legacy' ? ' · 历史重建' : '';
        const title = (duplicates.has(name) ? key : name) + label + ' · ' + records.length + ' 条指令';
        runSelect.add(new Option(title, key));
        if (records.some(row => row.record.job === wanted)) runSelect.value = key;
      }
      rows = runs.get(runSelect.value);
      runSelect.onchange = () => {
        rows = runs.get(runSelect.value);
        fillCommands();
        changeCommand();
      };
    }
    fillCommands(wanted);
    function renderActions() {
      const row = rows[select.selectedIndex];
      const {cell} = row.command;
      group.replaceChildren();
      target.querySelector('.snapshot-continuation')?.remove();
      const archived = row.record || savedByCell.get(cell);
      if (archived) {
        if (source === 'archive') target.append(continuationPicker(archived));
        group.append(savedCommandButton(archived, select.value));
        if (archived.modes?.length) {
          const mode = archived.modes.includes('physical') ? 'physical' : 'replay';
          group.append(commandButton(mode, {saved_job: archived.job}));
        }
      } else {
        for (const mode of row.modes) group.append(commandButton(mode, {batch_id: batch, result_id: run, cell}));
      }
      if (row.command.archive_only) group.append(snapshotElement('small', '此运行可查看已归档的快照。'));
      else if (!row.modes.length) group.append(snapshotElement('small', '仅可查看状态文件。旧记录缺少重建此类物体所需的数据。'));
      else if (!row.modes.includes('replay')) group.append(snapshotElement('small', '此快照未记录完整动作历史。'));
    }
    updateSavedCommands = jobs => {
      savedByCell.clear();
      for (const job of jobs) {
        if (job.batch === batch && job.run === archiveRun && job.status === 'completed' && !savedByCell.has(job.cell)) {
          savedByCell.set(job.cell, job);
        }
      }
      for (const [index, option] of Array.from(select.options).entries()) {
        option.textContent = option.dataset.title + (savedByCell.has(rows[index].command.cell) ? ' · 已保存' : '');
      }
      renderActions();
    };
    updateSavedCommands(saved);
    function changeCommand() {
      observedJob = null;
      document.getElementById('snapshot-output').hidden = true;
      document.getElementById('snapshot-job').replaceChildren();
      const next = new URLSearchParams(location.hash.slice(1));
      next.delete('job');
      if (source === 'archive') {
        for (const [key,value] of new FormData(snapshotForm)) next.set(key, value);
      }
      next.set('command', select.value);
      replaceSnapshotParams(next);
      renderActions();
    }
    select.onchange = changeCommand;
    if (/^[a-f0-9]{32}$/.test(linkedJob || '')) observeSnapshot(linkedJob, Boolean(linkedRecord));
  } catch (error) { if (snapshotQuery === query) target.textContent = error.message; }
}

snapshotForm.addEventListener('submit', event => {
  event.preventDefault();
  const params = new URLSearchParams(new FormData(snapshotForm));
  params.set('view', 'snapshots');
  history.pushState({}, '', '#' + params);
  showView('snapshots', {pushHistory:false});
});

document.getElementById('snapshot-file').addEventListener('change', async event => {
  const file = event.target.files[0], panel = document.getElementById('snapshot-import');
  panel.replaceChildren();
  if (!file) return;
  try {
    if (file.size > 95 * 1024 * 1024) throw new Error('请选择小于 95 MiB 的快照文件');
    const snapshot = JSON.parse(await file.text());
    if (!['post-command-v1', 'post-command-v2'].includes(snapshot.schema)) throw new Error('文件不是命令结束时的物理快照');
    panel.append(snapshotElement('p', snapshot.task + ' · Seed ' + snapshot.seed + ' · 布局 ' + snapshot.layout + ' · 命令 ' + snapshot.command.cell));
    const physical = Object.values(snapshot.objects).every(object =>
      ['Rigid', 'Geometry'].includes(object.kind) || (object.kind === 'Fluid' && object.particle_velocities_local?.length));
    if (physical) panel.append(commandButton('physical', {snapshot}));
    if (snapshot.schema === 'post-command-v2') panel.append(commandButton('replay', {snapshot}));
    if (!physical && snapshot.schema === 'post-command-v1') panel.append(snapshotElement('p', '此旧快照缺少恢复该类物体所需的数据。'));
  } catch (error) { panel.textContent = error.message; }
});
