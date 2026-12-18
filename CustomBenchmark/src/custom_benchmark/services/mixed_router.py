"""Share physical GPU memory while leasing each logical station exclusively.

Both engines may expose capacity N, but the scheduler sees only N stations. A
durable lease fences every start before network delivery and survives loss of a
reply, backend outage, or router restart. Only confirmed cleanup frees a lease.
"""
from copy import deepcopy
import hashlib
import json
import uuid

from custom_benchmark.registry import capabilities
from .beyond import BEYOND, is_beyond
from .router import BackendError, CUSTOM, namespace
from .runtime import safe_id
from .shared_router import LEGACY_CAPABILITY, SharedRouterService


TERMINAL = {'released', 'cancelled'}
CLEANED = {'absent', 'stopped', 'succeeded', 'failed', 'exception'}


def mixed_namespace(value):
    return BEYOND if is_beyond(value) else namespace(value)


def extra_tasks(snapshot, station=None):
    """Respect explicit per-station exclusions. A missing declaration enables nothing."""
    source = snapshot.get('benchmark_capabilities')
    if station is not None:
        row = next((r for r in snapshot.get('workstations', []) if r.get('workstation_id') == station), {})
        source = row.get('benchmark_capabilities', source)
    if not isinstance(source, list):
        return []
    matches = [entry.get('task_ids') for entry in source if isinstance(entry, dict) and is_beyond(entry)]
    if len(matches) != 1 or not isinstance(matches[0], list):
        return []
    tasks = matches[0]
    return tasks if all(isinstance(t, str) and t for t in tasks) and len(tasks) == len(set(tasks)) else []


class MixedRouterService(SharedRouterService):
    def _route(self, payload, *, start=False):
        if is_beyond(payload):
            if not self.config.enabled:
                raise ValueError('Custom routing is disabled')
            if payload.get('workstation_id') is not None:
                self._identity(payload)
            return 'custom'
        return super()._route(payload, start=start)

    def __init__(self, config, legacy, custom):
        super().__init__(config, legacy, custom)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS mixed_leases(
                id TEXT PRIMARY KEY, station TEXT NOT NULL, backend TEXT NOT NULL,
                command TEXT NOT NULL, state TEXT NOT NULL, response TEXT);
            CREATE UNIQUE INDEX IF NOT EXISTS mixed_station_owner ON mixed_leases(station)
                WHERE state NOT IN ('released','cancelled');
            CREATE TABLE IF NOT EXISTS mixed_observed(
                backend TEXT NOT NULL, station TEXT NOT NULL, body TEXT NOT NULL,
                PRIMARY KEY(backend,station));
            CREATE TABLE IF NOT EXISTS mixed_pool_observed(
                backend TEXT NOT NULL, gpu TEXT NOT NULL, body TEXT NOT NULL,
                PRIMARY KEY(backend,gpu));
            CREATE TABLE IF NOT EXISTS mixed_stops(id TEXT PRIMARY KEY,command TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS mixed_bindings(id TEXT PRIMARY KEY,body TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS mixed_capacity_ops(backend TEXT PRIMARY KEY,command TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS mixed_capacity_requests(id TEXT PRIMARY KEY,digest TEXT NOT NULL);
        """)
        self.db.commit()
        if not config.enabled and self.db.execute("SELECT 1 FROM mixed_leases WHERE state NOT IN ('released','cancelled')").fetchone():
            self.close()
            raise ValueError('Drain mixed execution leases before disabling the router')

    def _leases(self):
        return {row[0]: {'id': row[0], 'station': row[1], 'backend': row[2],
                         'command': json.loads(row[3]), 'state': row[4],
                         'response': json.loads(row[5]) if row[5] else None}
                for row in self.db.execute('SELECT * FROM mixed_leases')}

    def _set_state(self, execution, state, response=None):
        with self.db:
            if response is None:
                self.db.execute('UPDATE mixed_leases SET state=? WHERE id=?', (state, execution))
            else:
                self.db.execute('UPDATE mixed_leases SET state=?,response=? WHERE id=?',
                                (state, json.dumps(response), execution))

    def _check_identity(self, lease, supplied, *, event=False):
        saved = lease['command']['payload']
        self._same_execution(saved, supplied, identify=mixed_namespace)
        for key in ('process_id', 'gpu_id'):
            if supplied.get(key) is not None and saved.get(key) is not None and supplied[key] != saved[key]:
                raise ValueError('Execution identity conflicts with persisted command: ' + key)
        if event:
            for key in ('node_id', 'workstation_id', 'simulation_run_id', 'batch_id', 'item_id',
                        'resource_pool_id', 'process_id', 'gpu_id', 'policy_id', 'config_version'):
                if saved.get(key) is not None and supplied.get(key) != saved[key]:
                    raise ValueError('Lifecycle event has incomplete or conflicting identity: ' + key)
        record = self.db.execute('SELECT body FROM mixed_bindings WHERE id=?', (lease['id'],)).fetchone()
        binding = json.loads(record[0]) if record else {}
        for key in ('policy_session_id', 'policy_instance_id'):
            if binding.get(key) is not None and supplied.get(key) is not None and supplied[key] != binding[key]:
                raise ValueError('Policy binding conflicts with persisted execution: ' + key)
        if event and supplied.get('event_type') == 'policy_session_bound':
            values = {key: safe_id(supplied.get(key)) for key in ('policy_session_id', 'policy_instance_id')}
            with self.db:
                self.db.execute('INSERT OR REPLACE INTO mixed_bindings VALUES(?,?)', (lease['id'], json.dumps(values)))

    @staticmethod
    def _capacity_matches(snapshot, configured):
        if not snapshot.get('_reachable') or snapshot.get('workstations_per_gpu') != configured['workstations_per_gpu']:
            return False
        sizes = snapshot.get('pool_sizes', {})
        return all(sizes.get(pool, snapshot.get('workstations_per_gpu')) == size
                   for pool, size in configured['pool_sizes'].items())

    def _ensure_capacity(self, snapshots, configured):
        """Reconfirm effective capacity after a backend restart, with durable retry IDs."""
        for name, snapshot in snapshots.items():
            if not snapshot.get('_reachable'):
                continue
            if self._capacity_matches(snapshot, configured):
                with self.db:
                    self.db.execute('DELETE FROM mixed_capacity_ops WHERE backend=?', (name,))
                continue
            payload = {key: configured[key] for key in ('workstations_per_gpu', 'pool_sizes', 'revision')}
            prior = self.db.execute('SELECT command FROM mixed_capacity_ops WHERE backend=?', (name,)).fetchone()
            command = json.loads(prior[0]) if prior else None
            if command is None or command['payload'] != payload:
                command = {'node_id': self.config.node_id, 'command_id': 'mixed_capacity_' + uuid.uuid4().hex,
                           'command_type': 'configure_workstations', 'payload': payload}
                with self.db:
                    self.db.execute('INSERT OR REPLACE INTO mixed_capacity_ops VALUES(?,?)', (name, json.dumps(command)))
            try:
                self.backends[name].command(command)
                snapshots[name] = {**self.backends[name].status(), '_reachable': True}
            except BackendError:
                continue
            if self._capacity_matches(snapshots[name], configured):
                with self.db:
                    self.db.execute('DELETE FROM mixed_capacity_ops WHERE backend=?', (name,))
        return snapshots

    def _observe(self, snapshots):
        """Retain the last known occupancy when an engine becomes unreachable."""
        with self.db:
            for name, status in snapshots.items():
                if not status.get('_reachable'):
                    continue
                rows = status.get('workstations', [])
                for row in rows:
                    self._identity(row)
                self.db.execute('DELETE FROM mixed_observed WHERE backend=?', (name,))
                self.db.executemany('INSERT INTO mixed_observed VALUES(?,?,?)',
                                    [(name, row['workstation_id'], json.dumps(row)) for row in rows])
                # An active execution without a station cannot safely be assigned
                # a free slot. Preserve its pool across backend outages/restarts.
                for pool in status.get('resource_pools', []):
                    gpu = self._gpu(pool)
                    if gpu in self.config.shared_gpus:
                        self.db.execute('INSERT OR REPLACE INTO mixed_pool_observed VALUES(?,?,?)',
                                        (name, gpu, json.dumps(pool)))

    def _observed(self):
        result = {'legacy': {}, 'custom': {}}
        for name, station, body in self.db.execute('SELECT backend,station,body FROM mixed_observed'):
            result[name][station] = json.loads(body)
        return result

    def _pool_activity(self, gpu):
        result = {}
        for name, body in self.db.execute('SELECT backend,body FROM mixed_pool_observed WHERE gpu=?', (gpu,)):
            result[name] = set(json.loads(body).get('active_execution_ids', []))
        return result

    def _orphan_activity(self, gpu):
        observed = self._observed()
        leases = self._leases()
        for backend, active in self._pool_activity(gpu).items():
            known = {row.get('execution_id') for row in observed[backend].values() if self._gpu(row) == gpu}
            known.update(lease['id'] for lease in leases.values() if lease['backend'] == backend
                         and lease['state'] not in TERMINAL
                         and self._identity(lease['command']['payload'])[0] == gpu)
            if active - known:
                return True
        return False

    def _probe(self, lease):
        command = {'node_id': self.config.node_id, 'command_id': 'mixed_probe_' + uuid.uuid4().hex,
                   'command_type': 'reconcile_node', 'payload': {'executions': [lease['command']['payload']]}}
        reports = self.backends[lease['backend']].command(command).get('executions', [])
        if len(reports) != 1 or reports[0].get('execution_id') != lease['id']:
            raise BackendError('Invalid mixed execution reconciliation')
        report = reports[0]
        if report.get('benchmark_id') is not None and mixed_namespace(report) != mixed_namespace(lease['command']['payload']):
            raise BackendError('Reconciliation came from the wrong benchmark')
        if is_beyond(lease['command']['payload']) and not is_beyond(report):
            raise BackendError('Missing CustomBeyond identity')
        return report

    def _refresh_leases(self, snapshots):
        # A missing row is not proof of cleanup. Ask the owning backend, using a
        # fresh probe ID so its command-response cache cannot return old state.
        for lease in self._leases().values():
            if lease['state'] == 'cancel_requested':
                self._drive_cancel(lease)
                continue
            if lease['state'] not in {'forwarded', 'stopping'}:
                continue
            status = snapshots[lease['backend']]
            if not status.get('_reachable') or any(row.get('execution_id') == lease['id'] for row in status.get('workstations', [])):
                continue
            try:
                report = self._probe(lease)
            except BackendError:
                continue
            if report.get('cleaned') is True and report.get('state') in CLEANED:
                self._set_state(lease['id'], 'released')

    def _configure(self, command):
        if not self.config.enabled:
            return self.backends['legacy'].command(command)
        payload = command['payload']
        default, overrides = payload.get('workstations_per_gpu'), payload.get('pool_sizes', {})
        allowed = {self._pool(gpu) for gpu in self.config.shared_gpus}
        if (type(default) is not int or not 1 <= default <= 30 or not isinstance(overrides, dict)
                or set(overrides) - allowed or any(type(v) is not int or not 0 <= v <= 30 for v in overrides.values())
                or not isinstance(payload.get('revision'), str)):
            raise ValueError('Invalid mixed workstation capacity')
        configured = {'mode': 'mixed', 'workstations_per_gpu': default,
                      'pool_sizes': {pool: overrides.get(pool, default) for pool in allowed}, 'revision': payload['revision']}
        digest = hashlib.sha256(json.dumps(command, sort_keys=True).encode()).hexdigest()
        with self.lock:
            attempt = self.db.execute('SELECT digest FROM mixed_capacity_requests WHERE id=?', (command['command_id'],)).fetchone()
            intent = self.db.execute("SELECT value FROM configuration WHERE key='mixed_capacity_intent'").fetchone()
            if attempt and (attempt[0] != digest or not intent or intent[0] != command['command_id']):
                return {'accepted': False, 'duplicate': True, 'message': 'Capacity command was superseded'}
            if not attempt:
                with self.db:
                    self.db.execute('INSERT INTO mixed_capacity_requests VALUES(?,?)', (command['command_id'], digest))
                    self.db.execute("INSERT OR REPLACE INTO configuration VALUES('mixed_capacity_intent',?)", (command['command_id'],))
            prior = self.db.execute('SELECT digest,response FROM commands WHERE id=?', (command['command_id'],)).fetchone()
            if prior:
                if prior[0] != digest:
                    raise ValueError('command_id reused with different content')
                if self._configured() != configured:
                    return {'accepted': False, 'duplicate': True, 'message': 'Capacity command was superseded'}
                snapshots = self._ensure_capacity(self._snapshots(), configured)
                if all(self._capacity_matches(snapshot, configured) for snapshot in snapshots.values()):
                    return {**json.loads(prior[1]), 'duplicate': True}
                return {'accepted': False, 'duplicate': True, 'message': 'Awaiting observed backend capacity'}
            snapshots = self._snapshots()
            previous = self._configured()
            if not previous or previous.get('mode') != 'mixed':
                if (not all(s.get('_reachable') for s in snapshots.values())
                        or any(row.get('execution_id') or row.get('state') not in {'idle'}
                               for s in snapshots.values() for row in s.get('workstations', []))
                        or any(pool.get('active_execution_ids') for s in snapshots.values() for pool in s.get('resource_pools', []))
                        or not self._shared_ownership_cleaned()):
                    return {'accepted': False, 'message': 'Drain existing execution ownership before enabling mixed routing'}
            self._observe(snapshots)
            # Record a smaller admission limit before contacting either backend.
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO configuration VALUES('capacity',?)", (json.dumps(configured),))
            failures = []
            for name, backend in self.backends.items():
                forwarded = {'node_id': self.config.node_id, 'command_type': 'configure_workstations',
                             'payload': {**payload, 'pool_sizes': configured['pool_sizes']}}
                forwarded['command_id'] = self._derived_id(command, 'mixed_capacity_' + name)
                try:
                    reply = backend.command(forwarded)
                    if reply.get('accepted') is not True or reply.get('pool_sizes') != configured['pool_sizes']:
                        failures.append(name)
                except BackendError:
                    failures.append(name)
            if failures:
                return {'accepted': False, 'message': 'Awaiting mixed capacity confirmation: ' + ', '.join(failures)}
            draining = [lease['station'] for lease in self._leases().values() if lease['state'] not in TERMINAL
                        and self._identity(lease['command']['payload'])[1] > configured['pool_sizes'][self._pool(self._identity(lease['command']['payload'])[0])]]
            response = {'accepted': True, 'command_id': command['command_id'], 'workstations_per_gpu': default,
                        'pool_sizes': configured['pool_sizes'], 'draining_workstations': sorted(set(draining))}
            with self.db:
                self.db.execute('INSERT INTO commands VALUES(?,?,?)', (command['command_id'], digest, json.dumps(response)))
            return response

    def _shared_ownership_cleaned(self):
        for execution, raw, state in self.db.execute('SELECT id,command,state FROM shared_starts'):
            if state == 'cancelled':
                continue
            if state in {'pending', 'forwarding'}:
                return False
            command = json.loads(raw)
            lease = {'id': execution, 'command': command, 'backend': self._route(command['payload'])}
            try:
                report = self._probe(lease)
            except BackendError:
                return False
            if report.get('cleaned') is not True or report.get('state') not in CLEANED:
                return False
        return True

    @staticmethod
    def _occupied_row(row):
        return bool(row and (row.get('execution_id') or row.get('state') not in {'idle'}))

    def _backend_ready(self, snapshot, gpu, station):
        if not snapshot.get('_reachable'):
            return False
        rows = [row for row in snapshot.get('workstations', []) if row.get('workstation_id') == station]
        return (len(rows) == 1 and rows[0].get('state') == 'idle' and not rows[0].get('execution_id')
                and any(row.get('gpu_available') is True for row in self._rows(snapshot, gpu, 'resource_pools')))

    def status(self):
        if not self.config.enabled:
            return {**self.backends['legacy'].status(), 'router_enabled': False}
        with self.lock:
            snapshots = self._snapshots()
            configured = self._configured()
            if configured and configured.get('mode') == 'mixed':
                snapshots = self._ensure_capacity(snapshots, configured)
            self._observe(snapshots)
            self._refresh_leases(snapshots)
            if not configured or configured.get('mode') != 'mixed':
                return {'ready': False, 'router_enabled': True, 'routing_mode': 'mixed', 'mixed_benchmark_slots': True,
                        'pool_sizes': {}, 'workstations': [], 'processes': [], 'resource_pools': []}
            shared = snapshots['custom'].get('resident_stations') is True
            result = {**deepcopy(snapshots['legacy']), 'routing_mode': 'mixed', 'mixed_benchmark_slots': True,
                      'custom_memory': snapshots['custom'].get('custom_memory', {}),
                      'custom_scene_routing': snapshots['custom'].get('custom_scene_routing', {}),
                      'custom_solver_profiles': snapshots['custom'].get('custom_solver_profiles', {}),
                      'router_enabled': True, 'handoff_ready': True, 'ready': any(s.get('_reachable') for s in snapshots.values()),
                      'workstations_per_gpu': configured['workstations_per_gpu'], 'pool_sizes': configured['pool_sizes'],
                      'workstations': [], 'resource_pools': [], 'processes': [],
                      'benchmark_execution_profiles': [{'benchmark_id': CUSTOM[0], 'benchmark_version': CUSTOM[1],
                                                        'resident_stations': shared, 'worker_per_execution': not shared}]}
            extra = extra_tasks(snapshots['custom'])
            if extra:
                result['benchmark_execution_profiles'].append({
                    'benchmark_id': BEYOND[0], 'benchmark_version': BEYOND[1],
                    'resident_stations': False, 'worker_per_execution': True,
                })

            def available_tasks(name, station):
                if name == 'legacy':
                    return [LEGACY_CAPABILITY]
                supported = capabilities()
                tasks = [t for t in extra_tasks(snapshots['custom'], station) if t in extra]
                if tasks:
                    supported.append({'benchmark_id': BEYOND[0], 'benchmark_version': BEYOND[1], 'task_ids': tasks})
                return supported

            observed = self._observed()
            leases = {row['station']: row for row in self._leases().values() if row['state'] not in TERMINAL}
            for gpu in self.config.shared_gpus:
                pool = self._pool(gpu)
                names = {self._station(gpu, slot) for slot in range(1, configured['pool_sizes'][pool] + 1)}
                names.update(station for station, lease in leases.items() if self._identity(lease['command']['payload'])[0] == gpu)
                for rows in observed.values():
                    names.update(name for name, row in rows.items() if self._gpu(row) == gpu and self._occupied_row(row))
                active_ids, available = set(), False
                orphan_activity = self._orphan_activity(gpu)
                for station in sorted(names):
                    lease = leases.get(station)
                    occupied = [(name, rows[station]) for name, rows in observed.items() if self._occupied_row(rows.get(station))]
                    conflict = len(occupied) > 1 or (lease and any(name != lease['backend'] or
                                row.get('execution_id') not in (None, lease['id']) for name, row in occupied))
                    row = {'workstation_id': station, 'gpu_index': gpu, 'process_id': 'benchmark-router-gpu-' + gpu,
                           'state': 'idle', 'benchmark_capabilities': []}
                    if lease:
                        row.update(deepcopy(lease['command']['payload']))
                        live = next((item for name, item in occupied if name == lease['backend'] and item.get('execution_id') == lease['id']), None)
                        row['state'] = live.get('state', 'running') if live else 'preparing'
                        if not snapshots[lease['backend']].get('_reachable') or lease['state'] in {'stopping', 'cancel_requested'}:
                            row['state'] = 'unresolved' if not snapshots[lease['backend']].get('_reachable') else 'stopping'
                        row['benchmark_capabilities'] = available_tasks(lease['backend'], station)
                        active_ids.add(lease['id'])
                    elif occupied:
                        row.update(deepcopy(occupied[0][1]))
                        row['state'] = 'unresolved'
                    else:
                        for name, snapshot in snapshots.items():
                            if self._backend_ready(snapshot, gpu, station):
                                row['benchmark_capabilities'].extend(available_tasks(name, station))
                        if not row['benchmark_capabilities']:
                            row['state'] = 'error'
                    if conflict:
                        row.update(state='unhealthy', benchmark_capabilities=[])
                    elif orphan_activity:
                        row['benchmark_capabilities'] = []
                        if row['state'] == 'idle':
                            row['state'] = 'unresolved'
                    # Physical process/container IDs are backend details, not station identity.
                    row['process_id'] = 'benchmark-router-gpu-' + gpu
                    if row.get('execution_id'):
                        active_ids.add(row['execution_id'])
                    available |= row['state'] == 'idle' and bool(row['benchmark_capabilities'])
                    result['workstations'].append(row)
                # Keep actual backend activity even if an invalid/missing station row
                # prevents it from being represented as a schedulable station.
                for ids in self._pool_activity(gpu).values():
                    active_ids.update(ids)
                result['resource_pools'].append({'gpu_index': gpu, 'gpu_available': not orphan_activity and (available or bool(active_ids)),
                                                'active_execution_ids': sorted(active_ids)})
                result['processes'].append({'gpu_index': gpu, 'process_id': 'benchmark-router-gpu-' + gpu,
                                            'state': 'running' if names else 'stopped'})
            result.pop('_reachable', None)
            return result

    def _remember_command(self, command):
        if (not isinstance(command, dict) or command.get('node_id') != self.config.node_id
                or not isinstance(command.get('payload'), dict)):
            raise ValueError('Invalid mixed command identity')
        cid = safe_id(command.get('command_id'))
        raw = json.dumps(command, sort_keys=True, separators=(',', ':'))
        with self.lock, self.db:
            seen = self.db.execute('SELECT body FROM shared_command_ids WHERE id=?', (cid,)).fetchone()
            if seen and seen[0] != raw:
                raise ValueError('command_id reused with different content')
            self.db.execute('INSERT OR IGNORE INTO shared_command_ids VALUES(?,?)', (cid, raw))

    def command(self, command):
        self._remember_command(command)
        kind, payload = command['command_type'], command['payload']
        if kind == 'configure_workstations':
            return self._configure(command)
        if kind == 'reconcile_node':
            return self._reconcile(command)
        with self.lock:
            if kind == 'reclaim_idle_worker':
                pool = payload.get('resource_pool_id')
                if pool not in {self._pool(gpu) for gpu in self.config.shared_gpus}:
                    raise ValueError('Unknown mixed resource pool')
                if any(lease['backend'] == 'legacy' and lease['state'] not in TERMINAL
                       and lease['command']['payload'].get('resource_pool_id') == pool for lease in self._leases().values()):
                    return {'accepted': False, 'message': 'Legacy worker still has reserved executions'}
                status = self.backends['legacy'].status()
                if any(row.get('execution_id') for row in status.get('workstations', []) if self._pool(self._gpu(row)) == pool):
                    return {'accepted': False, 'message': 'Legacy worker is still busy'}
                return self.backends['legacy'].command(command)
            if kind not in {'start_execution', 'stop_execution'}:
                raise ValueError('Unsupported mixed command')
            backend = self._route(payload)
            gpu, slot = self._identity(payload)
            execution = safe_id(payload.get('execution_id'))
            lease = self._leases().get(execution)
            if lease:
                self._check_identity(lease, payload)
            if kind == 'stop_execution':
                return self._stop(command, backend, lease)
            if lease:
                if lease['state'] in TERMINAL or lease['state'] in {'stopping', 'cancel_requested'}:
                    return {'accepted': True, 'duplicate': True, 'cancelled': lease['state'] != 'released'}
                if lease['command'] != command:
                    raise ValueError('Execution identity already belongs to another command')
                if lease['state'] == 'forwarded':
                    return {**(lease['response'] or {'accepted': True}), 'duplicate': True}
            configured = self._configured()
            if not self.config.enabled or not configured or configured.get('mode') != 'mixed' or slot > configured['pool_sizes'].get(self._pool(gpu), 0):
                return {'accepted': False, 'message': 'Mixed workstation is not enabled'}
            snapshots = self._snapshots()
            snapshots = self._ensure_capacity(snapshots, configured)
            self._observe(snapshots)
            self._refresh_leases(snapshots)
            if self._orphan_activity(gpu):
                return {'accepted': False, 'message': 'GPU has an active execution without a confirmed workstation'}
            for other in self._leases().values():
                if other['id'] != execution and other['station'] == payload['workstation_id'] and other['state'] not in TERMINAL:
                    return {'accepted': False, 'message': 'Workstation is durably reserved by another execution'}
            for name, rows in self._observed().items():
                occupied = rows.get(payload['workstation_id'])
                if self._occupied_row(occupied) and (name != backend or occupied.get('execution_id') != execution):
                    return {'accepted': False, 'message': 'Workstation is occupied or its cleanup is unconfirmed'}
            if not lease:
                # Fresh starts require an authoritative idle row from their engine.
                if not self._backend_ready(snapshots[backend], gpu, payload['workstation_id']):
                    return {'accepted': False, 'message': 'Selected backend workstation is not ready'}
                if is_beyond(payload) and (
                        payload.get('task_name') not in extra_tasks(snapshots[backend]) or
                        payload.get('task_name') not in extra_tasks(snapshots[backend], payload['workstation_id'])):
                    return {'accepted': False, 'message': 'Selected workstation lacks CustomBeyond task'}
                if is_beyond(payload):
                    # Validate before reserving a durable lease. A rejected layout never occupied a slot.
                    layouts = snapshots[backend].get('custom_beyond_layouts', {}).get(payload['task_name'], {})
                    seed, layout = payload.get('seed', 0), payload.get('layout_id', 0)
                    if type(seed) is not int or type(layout) is not int or layout not in layouts.get(str(seed), []):
                        raise ValueError('Unsupported CustomBeyond seed or layout')
                    if payload.get('policy_session_id'):
                        raise ValueError('A policy session must be created by the runtime')
                with self.db:
                    self.db.execute('INSERT INTO mixed_leases VALUES(?,?,?,?,?,NULL)',
                                    (execution, payload['workstation_id'], backend, json.dumps(command), 'pending'))
            self._set_state(execution, 'forwarding')
            response = self.backends[backend].command(command)
            if response.get('accepted') is True:
                self._set_state(execution, 'forwarded', response)
            else:
                self._set_state(execution, 'pending')
            return response

    def _stop(self, command, backend, lease):
        payload = command['payload']
        execution = payload['execution_id']
        if lease and lease['state'] in TERMINAL:
            return {'accepted': True, 'duplicate': True}
        if lease and lease['state'] in {'forwarding', 'cancel_requested'}:
            with self.db:
                self.db.execute('INSERT OR REPLACE INTO mixed_stops VALUES(?,?)', (execution, json.dumps(command)))
                self._set_state(execution, 'cancel_requested')
            self._drive_cancel({**lease, 'state': 'cancel_requested'})
            return {'accepted': True, 'cancellation_pending': True}
        absent = lease and lease['state'] == 'pending'
        if not lease:
            probe = lease or {'id': execution, 'backend': backend, 'command': command}
            report = self._probe(probe)
            absent = report.get('state') in CLEANED and report.get('cleaned') is True
        if absent:
            with self.db:
                if lease:
                    self._set_state(execution, 'cancelled')
                else:
                    self.db.execute('INSERT INTO mixed_leases VALUES(?,?,?,?,?,NULL)',
                                    (execution, payload['workstation_id'], backend, json.dumps(command), 'cancelled'))
                self._emit_local('command_accepted', payload, command_id=command['command_id'])
                self._emit_local('execution_stopped', payload, command_id=command['command_id'])
                self._emit_local('execution_released', payload, final_state='stopped')
            return {'accepted': True}
        if lease:
            self._set_state(execution, 'stopping')
        return self.backends[backend].command(command)

    def _drive_cancel(self, lease, *, receipt=False):
        """Never free an uncertain start from a momentary 'absent' response.

        Both runtimes serialize a received start into their journal before its
        receipt events. Once receipt is proved, a stop can safely follow it.
        A start that was never received stays quarantined rather than being
        replayed merely to cancel it (which could create a policy session).
        """
        try:
            report = self._probe(lease)
            if report.get('state') == 'absent' and not receipt:
                return
            if report.get('state') == 'unknown':
                return
            if report.get('cleaned') is True and report.get('state') in CLEANED:
                self._set_state(lease['id'], 'released')
                return
            row = self.db.execute('SELECT command FROM mixed_stops WHERE id=?', (lease['id'],)).fetchone()
            if row:
                reply = self.backends[lease['backend']].command(json.loads(row[0]))
                if reply.get('accepted') is True:
                    self._set_state(lease['id'], 'stopping')
        except BackendError:
            return

    def _reconcile(self, command):
        requested = command['payload'].get('executions', [])
        if not isinstance(requested, list) or any(not isinstance(row, dict) for row in requested):
            raise ValueError('Reconciliation requires an execution array')
        reports, seen = [], set()
        with self.lock:
            for item in requested:
                execution = safe_id(item.get('execution_id'))
                if execution in seen:
                    raise ValueError('Duplicate reconciliation execution')
                seen.add(execution)
                lease = self._leases().get(execution)
                backend = self._route(item)
                if lease:
                    self._check_identity(lease, item)
                bid, version = mixed_namespace(item)
                if lease and lease['state'] in TERMINAL | {'pending'}:
                    terminal = lease['state'] in TERMINAL
                    reports.append({'execution_id': execution, 'benchmark_id': bid, 'benchmark_version': version,
                                    'state': 'absent' if terminal else 'running', 'cleaned': terminal})
                    continue
                try:
                    report = self._probe(lease or {'id': execution, 'backend': backend, 'command': {'payload': item}})
                except BackendError:
                    reports.append({'execution_id': execution, 'benchmark_id': bid, 'benchmark_version': version,
                                    'state': 'unknown', 'cleaned': False})
                    continue
                if lease and lease['state'] in {'forwarding', 'cancel_requested'} and report.get('state') == 'absent':
                    report.update(state='running', cleaned=False)
                elif lease and report.get('cleaned') is True and report.get('state') in CLEANED:
                    self._set_state(execution, 'released')
                reports.append({**report, 'benchmark_id': bid, 'benchmark_version': version})
        return {'command_id': command['command_id'], 'executions': reports}

    def events(self):
        import base64
        merged = []
        for name, backend in self.backends.items():
            try:
                events = backend.events()
            except BackendError:
                continue
            for event in events:
                raw = event.get('event_id')
                if not isinstance(raw, str) or not raw or len(raw.encode()) > 4096:
                    raise BackendError('Invalid backend event ID')
                with self.lock:
                    lease = self._leases().get(event.get('execution_id'))
                    if lease:
                        if lease['backend'] != name:
                            raise BackendError('Execution event came from the wrong backend')
                        self._check_identity(lease, event, event=True)
                        if event.get('event_type') == 'execution_released':
                            self._set_state(lease['id'], 'released')
                        elif lease['state'] == 'cancel_requested':
                            self._drive_cancel(lease, receipt=True)
                        elif lease['state'] == 'forwarding':
                            self._set_state(lease['id'], 'forwarded', {'accepted': True})
                key = base64.urlsafe_b64encode(raw.encode()).decode().rstrip('=')
                merged.append({**event, 'event_id': f'router_{name}_{key}'})
        with self.lock:
            merged.extend({**json.loads(row[1]), 'event_id': 'shared_' + row[0]}
                          for row in self.db.execute('SELECT id,body FROM shared_events WHERE acked=0 ORDER BY rowid LIMIT 500'))
        return merged
