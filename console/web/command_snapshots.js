const snapshotApi = '/api/command-snapshots';
const snapshotForm = document.getElementById('snapshot-search');
const snapshotPanel = document.getElementById('episode-snapshots');
const cachedCommandLists = new Map();
let inventory = null;
let historyCache = null;
function savedCommandJobs() {
  if (!historyCache || Date.now() - historyCache.at > 20000) {
    historyCache = {at: Date.now(), response: snapshotRequest('/history').then(data => data.jobs)};
  }
  return historyCache.response;
}

let snapshotLocation = '';
let snapshotQuery = 0;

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
      const saved = new Set(jobs.filter(job => job.batch === batch && job.run === run && job.status === 'completed').map(job => job.cell));
      badge.textContent = data.commands.length ? '可回放 · ' + data.commands.length + ' 条命令'
        : data.reason?.includes('缺少 actions.json') ? '无动作快照' : '暂无可回放命令';
      if (saved.size) badge.textContent += ' · 已保存 ' + saved.size + ' 个快照';
      badge.title = data.reason || badge.textContent;
    }).catch(() => { badge.textContent = '快照状态读取失败'; });
  }
}

function mountCommandSnapshots(parent, source, batch = '', run = '') {
  parent.append(snapshotPanel);
  snapshotPanel.hidden = false;
  snapshotPanel.dataset.source = source;
  snapshotPanel.dataset.batch = batch;
  snapshotPanel.dataset.run = run;
  snapshotForm.hidden = source !== 'archive';
  snapshotPanel.querySelector('details').hidden = source !== 'archive';
  const params = new URLSearchParams(location.hash.slice(1));
  const key = source === 'run' ? source + '/' + batch + '/' + run : source + '/' + params.toString();
  if (key === snapshotLocation) return;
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
  setChoices(snapshotForm.elements.layout, bySeed.map(row => row.layout), layout);
}

snapshotForm.addEventListener('change', () => {
  if (inventory) archiveChoices(inventory, snapshotForm.elements.task.value, snapshotForm.elements.seed.value, snapshotForm.elements.layout.value);
  snapshotForm.requestSubmit();
});

document.addEventListener('click', event => {
  const source = event.target.closest('[data-episode-source]')?.dataset.episodeSource;
  if (!source) return;
  if (source === 'archive') {
    history.pushState({}, '', '#view=episodes&source=archive');
    showView('episodes', {pushHistory:false});
  } else {
    episodeRoute();
    // The panel is shared with the archive tab and may have moved since the last render.
    const main = document.querySelector('[data-slot="episode-content"]');
    main._result = null;
    showView('episodes', {pushHistory:false});
  }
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

async function observeSnapshot(job) {
  observedJob = job;
  const output = document.getElementById('snapshot-job');
  document.getElementById('snapshot-output').hidden = false;
  output.textContent = '正在读取仿真状态…';
  try {
    while (observedJob === job) {
      const data = await snapshotRequest('/jobs/' + job);
      if (observedJob !== job) return;
      if (data.status === 'failed') throw new Error(data.error);
      if (data.status === 'completed') {
        historyCache = null;
        const method = {physical: '恢复物理状态', verified_action_replay: '回放并校对物理状态', action_replay: '按记录步数回放'}[data.report.method];
        output.replaceChildren(snapshotElement('strong', method || data.report.method));
        output.append(snapshotElement('p', '命令结束于第 ' + data.report.action_step + ' 个动作，物理时钟 ' + data.report.physics_step + ' 步。'));
        const gallery = snapshotElement('div', '');
        gallery.className = 'snapshot-cameras';
        output.append(gallery);
        for (const [name, encoded] of Object.entries(data.images || {})) {
          const image = document.createElement('img');
          image.alt = name;
          image.style.maxWidth = '100%';
          image.src = 'data:image/jpeg;base64,' + encoded;
          const figure = document.createElement('figure');
          const label = {cam_head: '头部相机', cam_left_wrist: '左腕相机', cam_right_wrist: '右腕相机'}[name] || name;
          figure.append(image, snapshotElement('figcaption', label));
          gallery.append(figure);
        }
        const link = snapshotElement('a', '下载命令结束时的状态 JSON');
        link.href = snapshotApi + '/jobs/' + job + '/state';
        link.download = 'command-' + job + '.json';
        output.append(link);
        if (data.report.method !== 'physical' && data.modes?.includes('physical')) {
          output.append(commandButton('physical', {saved_job: job}));
        }
        if (snapshotPanel.dataset.source === 'run') {
          const {batch, run} = snapshotPanel.dataset;
          const jobs = await savedCommandJobs().catch(() => []);
          if (observedJob === job) {
            for (const group of document.querySelectorAll('#snapshot-records [data-command-cell]')) {
              addSavedButton(group, jobs, batch, run, Number(group.dataset.commandCell));
            }
            const list = document.querySelector('[data-slot="episode-record-list"]');
            if (list) {
              for (const badge of list.querySelectorAll('[data-snapshot-badge]')) badge.dataset.checked = '0';
              updateCommandBadges(list);
            }
          }
        }
        return;
      }
      output.textContent = data.status === 'queued' ? '已排队，等待独立仿真工位' : '工位正在重建命令结束时的场景…';
      await new Promise(resolve => setTimeout(resolve, 2500));
    }
  } catch (error) { if (observedJob === job) output.textContent = error.message; }
}

function addSavedButton(group, jobs, batch, run, cell) {
  const record = jobs.find(item => item.batch === batch && item.run === run && item.cell === cell && item.status === 'completed');
  if (!record || group.querySelector('[data-saved-command]')) return;
  const button = snapshotElement('button', '查看已保存快照');
  button.className = 'button';
  button.dataset.savedCommand = record.job;
  button.onclick = () => {
    const params = new URLSearchParams(location.hash.slice(1));
    params.set('job', record.job);
    history.replaceState({}, '', '#' + params);
    observeSnapshot(record.job);
  };
  group.append(button);
}

function commandButton(mode, body) {
  const button = snapshotElement('button', mode === 'physical' ? '恢复物理状态' : '回放至命令结束');
  button.type = 'button';
  button.className = 'button';
  button.onclick = async () => {
    button.disabled = true;
    try {
      const {job} = await snapshotRequest('/jobs', {...body, mode});
      historyCache = null;
      const params = new URLSearchParams(location.hash.slice(1));
      params.set('job', job);
      history.replaceState({}, '', '#' + params);
      await observeSnapshot(job);
    } catch (error) {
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
  document.getElementById('snapshot-output').hidden = true;
  if (/^[a-f0-9]{32}$/.test(params.get('job') || '')) observeSnapshot(params.get('job'));
  const {batch, run, source} = snapshotPanel.dataset;
  target.textContent = '正在读取命令记录…';
  try {
    let data;
    if (source === 'run') {
      data = await runCommandList(batch, run);
    } else {
      if (!inventory) inventory = (await snapshotRequest('/inventory')).records;
      if (snapshotQuery !== query) return;
      archiveChoices(inventory, params.get('task') || 'stack_blocks', params.get('seed'), params.get('layout'));
      if (!inventory.length) {
        target.textContent = '原工位池没有已归档的命令快照。';
        return;
      }
      data = await snapshotRequest('/catalog?' + new URLSearchParams(new FormData(snapshotForm)));
    }
    if (snapshotQuery !== query) return;
    const saved = source === 'run' ? await savedCommandJobs().catch(() => []) : [];
    if (snapshotQuery !== query) return;
    const rows = data.rows || (data.commands || []).map(command => ({command, modes: ['replay'], run}));
    target.replaceChildren(snapshotElement('strong', run ? '本次运行 · ' + run : '原池命令记录 · ' + rows.length + ' 条'));
    if (!rows.length) target.append(snapshotElement('p', data.reason || '此任务、seed 和布局没有已保存的命令快照。'));
    for (const row of rows) {
      const {cell, start_step, end_step} = row.command;
      const group = document.createElement('div');
      group.append(snapshotElement('p', '命令 ' + cell + ' · 第 ' + start_step + ' → ' + end_step + ' 步' + (run ? '' : ' · ' + row.run)));
      const body = row.source ? {source: row.source} : {batch_id: batch, result_id: run, cell};
      group.dataset.commandCell = cell;
      addSavedButton(group, saved, batch, run, cell);
      for (const mode of row.modes) group.append(commandButton(mode, body));
      if (row.source) {
        const download = snapshotElement('a', '下载原快照');
        download.href = snapshotApi + '/source?' + new URLSearchParams({source:row.source});
        download.download = 'command-' + cell + '.json';
        group.append(download);
      }
      if (!row.modes.length) group.append(snapshotElement('small', '仅可查看状态文件。旧记录缺少重建此类物体所需的数据。'));
      else if (!row.modes.includes('replay')) group.append(snapshotElement('small', '此快照未记录完整动作历史。'));
      target.append(group);
    }
  } catch (error) { if (snapshotQuery === query) target.textContent = error.message; }
}

snapshotForm.addEventListener('submit', event => {
  event.preventDefault();
  const params = new URLSearchParams(new FormData(snapshotForm));
  params.set('view', 'episodes');
  params.set('source', 'archive');
  history.pushState({}, '', '#' + params);
  renderEpisodePage();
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
