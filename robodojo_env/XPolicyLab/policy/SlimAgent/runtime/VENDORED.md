# SlimAgent private runtime

This directory is a working-tree snapshot of this repository's `src/robodojo`
runtime, including the current motion, gripper-feedback and image-history fixes.
It is imported only as `XPolicyLab.policy.SlimAgent.runtime` (or underneath
the importing policy package), never installed or aliased as top-level `robodojo`.
Other policies continue to use their existing runtime.

`SOURCE.json` records the source base commit and SHA-256 hashes of the original
source bytes. The snapshot includes uncommitted source changes, so the base commit
alone does not identify its contents. The unused standalone CLI entrypoints are
excluded. Knowledge Markdown, LICENSE and NOTICE are included for distribution.

The initial bundling changes relocated namespaces/resources:

- `robots.py` resolves adapter imports relative to this package.
- `robodojo_xpl_rgb.py` points its host at this package's host module.
- `prompt.py` reads knowledge resources from this package.

The private copy now also implements phase-one progressive disclosure: a compact
core contract and API index replace the eager full prompt, and a read-only skill
loader supplies detailed operating guides/API documentation on first use. The
tool interface and prompt assembly are therefore intentionally different from the
shared source. `SOURCE.json` still records the **original imported snapshot**,
not hashes of the subsequent private implementation.

Existing `robodojo` strings in observation/action protocols, robot identifiers,
environment variables and result schemas are intentionally unchanged; they are
not imports. Motion implementations and the official client contract are unchanged
by the original progressive-disclosure work.

Integration with the updated repository also carries forward provider-error
classification and unique request archive numbering, so planner retries preserve
earlier exchanges and non-retryable quota failures stop promptly.

Subsequent private changes add a model-reply action boundary (including required
current camera evidence), staged push primitives, and typed multiview geometry
quality/provenance. These affect only Slim's runtime/API documentation; its
ObjectSight reference intentionally differs from the shared robot API. The original
SOURCE.json continues to describe the import baseline, not current private bytes.

SlimAgent additionally bounds model-facing text with deterministic context
checkpoints and complete sandbox-readable output archives, projects retained images
to a visual suffix, and deduplicates compact skill/API documentation. Skill delivery
state resets at compaction. Its read-only reachability candidate checker reuses the
strict motion planner; repeated unchanged zero-action IK failures can be reused by
the primitive wrapper. These optimizations do not relax action, grasp or collision
evidence requirements and do not change the shared runtime or SlimRoboHarness.

Changes to the repository's shared runtime are not automatically picked up here.
Future SlimAgent runtime fixes must update this private copy and its tests.
When deliberately refreshing from the shared source, preserve namespace relocation
and private prompt/tool behavior, record the new source snapshot, and rerun isolation
and policy regression tests.

The official XPolicyLab framework, simulator, Python dependencies and configured
model/SAM3 services remain external dependencies. Bundling this library does not
by itself supply those services or establish official evaluation readiness.
