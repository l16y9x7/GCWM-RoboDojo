"""Runtime hashes must cover imported and locally authored engine files."""
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from custom_benchmark.simulation import bootstrap
from custom_benchmark.simulation.runtime_snapshot import (
    refreshed_manifest, runtime_source_files, verify_runtime_manifest,
)


ROOT = Path(__file__).resolve().parents[1]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def maintainer_tool():
    spec = importlib.util.spec_from_file_location('_test_vendor_snapshot', ROOT/'runtime/vendor_snapshot.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RuntimeSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)/'runtime'
        self.put('env/engine.py', b'# imported engine\n')
        self.put('task/CustomBenchmark/tasks/procedural.py', b'# original host\n')
        self.put('task/CustomBenchmark/task_registry.py', b'# original registry\n')
        self.put('task/CustomBenchmark/config/task.yml', b'key: value\n')
        self.put('env_cfg/settings.yaml', b'key: value\n')
        self.put('env_cfg/robot.json', b'{}\n')
        original = (self.root/'env/engine.py').read_bytes()
        self.manifest = refreshed_manifest(self.root, {
            'schema_version': 1, 'source_project': 'RoboDojo', 'source_revision': 'source-revision',
            'files': [{'path': 'env/engine.py', 'source': 'env/engine.py',
                       'source_sha256': digest(original), 'sha256': digest(original), 'modified': False}],
        })
        self.save()

    def put(self, relative, data):
        path = self.root/relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def save(self, manifest=None):
        (self.root/'vendor_manifest.json').write_text(json.dumps(manifest or self.manifest), encoding='utf-8')

    def test_preflight_verifies_both_owners_and_complete_source_inventory(self):
        with patch.object(bootstrap, 'RUNTIME_ROOT', self.root):
            result = bootstrap.verify_snapshot()
        self.assertEqual(result, {'verified_files': 6, 'vendored_files': 1, 'authored_files': 5,
                                  'source_revision': 'source-revision'})
        self.assertEqual(runtime_source_files(self.root),
                         {record['path'] for group in ('files','authored_files') for record in self.manifest[group]})

    def test_tampering_either_owner_or_removing_a_declared_file_fails(self):
        for relative in ('env/engine.py','task/CustomBenchmark/tasks/procedural.py'):
            with self.subTest(path=relative):
                path = self.root/relative
                original = path.read_bytes()
                path.write_bytes(original+b'# altered\n')
                with self.assertRaisesRegex(RuntimeError, 'missing or changed'):
                    verify_runtime_manifest(self.root, self.manifest)
                path.unlink()
                with self.assertRaisesRegex(RuntimeError, 'missing or changed'):
                    verify_runtime_manifest(self.root, self.manifest)
                path.write_bytes(original)

    def test_new_code_or_configuration_is_rejected_until_recorded(self):
        for suffix in ('.py','.yml','.yaml','.json'):
            with self.subTest(suffix=suffix):
                path = self.put('new_task'+suffix, b'{}\n')
                with self.assertRaisesRegex(RuntimeError, 'unlisted runtime files: new_task'):
                    verify_runtime_manifest(self.root, self.manifest)
                path.unlink()

    def test_omitted_authored_list_or_entry_cannot_silently_pass(self):
        manifest = deepcopy(self.manifest)
        manifest.pop('authored_files')
        with self.assertRaisesRegex(RuntimeError, 'missing authored_files'):
            verify_runtime_manifest(self.root, manifest)
        manifest = deepcopy(self.manifest)
        manifest['authored_files'].pop()
        with self.assertRaisesRegex(RuntimeError, 'unlisted runtime files'):
            verify_runtime_manifest(self.root, manifest)

    def test_duplicate_ownership_and_path_escape_are_rejected(self):
        manifest = deepcopy(self.manifest)
        manifest['authored_files'].append(deepcopy(manifest['files'][0]))
        with self.assertRaisesRegex(RuntimeError, 'Duplicate runtime file ownership'):
            verify_runtime_manifest(self.root, manifest)
        for relative in ('../outside.py','/absolute.py','env\\engine.py','C:/outside.py'):
            with self.subTest(path=relative):
                manifest = deepcopy(self.manifest)
                manifest['authored_files'][0]['path'] = relative
                with self.assertRaisesRegex(RuntimeError, 'Unsafe runtime manifest path'):
                    verify_runtime_manifest(self.root, manifest)

    def test_generated_caches_and_readme_do_not_enter_runtime_source_inventory(self):
        for relative in ('__pycache__/module.py','.pytest_cache/test.json','.mypy_cache/file.json',
                         '.ruff_cache/file.json','.git/config.json','README.md'):
            self.put(relative, b'ignored\n')
        self.assertEqual(verify_runtime_manifest(self.root, self.manifest)['verified_files'], 6)

    def test_refresh_preserves_source_provenance_and_authored_metadata(self):
        tool = maintainer_tool()
        before = deepcopy(self.manifest['files'][0])
        self.manifest['authored_files'][0]['maintainer_note'] = 'original code'
        authored = self.manifest['authored_files'][0]['path']
        self.save()
        self.put('env/engine.py', b'# reviewed private patch\n')
        self.put(authored, b'# reviewed original change\n')
        self.put('task/CustomBenchmark/config/new_task.yml', b'kind: new\n')
        with patch('builtins.print'):
            result = tool.refresh_manifest(self.root)
        self.assertEqual(result['files'][0]['source_sha256'], before['source_sha256'])
        self.assertEqual(result['files'][0]['source'], before['source'])
        self.assertTrue(result['files'][0]['modified'])
        self.assertEqual(result['source_revision'], 'source-revision')
        by_path = {entry['path']:entry for entry in result['authored_files']}
        self.assertEqual(by_path[authored]['maintainer_note'], 'original code')
        self.assertIn('task/CustomBenchmark/config/new_task.yml', by_path)
        self.assertEqual(verify_runtime_manifest(self.root,result)['verified_files'], 7)

    def test_refresh_rejects_missing_previously_declared_file(self):
        (self.root/'task/CustomBenchmark/task_registry.py').unlink()
        with self.assertRaisesRegex(RuntimeError, 'Cannot refresh missing runtime file'):
            refreshed_manifest(self.root, self.manifest)

    def test_revendor_preserves_authored_inventory_and_existing_provenance(self):
        source = Path(self.temporary.name)/'source'
        imported = ['env/engine.py','utils/helper.py','env_cfg/arx_x5.yml','env_cfg/sim/sim_config.yml',
                    'env_cfg/scene/default.yml','env_cfg/robot/dual_x5.yml','env_cfg/robot/_robot_info.json',
                    'env_cfg/camera/camera_config.yml','env_cfg/camera/template.py',
                    'task/RoboDojo/tasks/arrange_tableware_relations.py',
                    'task/RoboDojo/config/arrange_tableware_relations.yml','scripts/internal/smoke_tableware_task.py',
                    'LICENSE']
        for relative in imported:
            path=source/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('# source\n')
        # This installed upstream file disappeared from the new source release;
        # it must retain imported provenance rather than becoming authored code.
        original = b'# older imported helper\n'
        self.put('env/retained.py', original)
        retained = {'path':'env/retained.py','source':'env/retained.py','source_sha256':digest(original),
                    'sha256':digest(original),'modified':False}
        self.manifest['files'].append(retained);self.save()
        before = deepcopy(self.manifest['authored_files'])
        tool = maintainer_tool()
        with patch.object(tool.subprocess,'check_output',return_value='new-revision\n'), patch('builtins.print'):
            tool.snapshot(source,self.root)
        after=json.loads((self.root/'vendor_manifest.json').read_text())
        self.assertTrue(all(record in after['authored_files'] for record in before))
        self.assertIn(retained, after['files'])
        self.assertGreater(verify_runtime_manifest(self.root,after)['authored_files'],len(before))

    def test_revendor_refuses_to_replace_an_existing_authored_file(self):
        source=Path(self.temporary.name)/'source'
        path=source/'env/local.py';path.parent.mkdir(parents=True);path.write_text('# upstream new file\n')
        original=b'# our independently authored file\n'
        self.put('env/local.py',original)
        tool=maintainer_tool()
        with self.assertRaisesRegex(RuntimeError,'would overwrite a CustomBenchmark-authored file'):
            tool.snapshot(source,self.root)
        self.assertEqual((self.root/'env/local.py').read_bytes(),original)


if __name__=='__main__':
    unittest.main()
