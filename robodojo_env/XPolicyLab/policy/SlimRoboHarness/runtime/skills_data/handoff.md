# Two-arm handoff: preserve support until transfer is verified

Plan mutually reachable poses and visibility for the current object. Approach from opposing sides
with compatible finger orientation; do not blindly use fixed coordinates. Include both grippers,
the object and arm paths in clearance checks. Move one hand at a time.

Keep these stages in separate calls, with inspection between them:
1. Keep the supporting hand still and its gripper closed while the receiving hand approaches.
2. Stop and inspect alignment before closing the receiving gripper in its own call.
3. Use current images and object support to establish a secure receiving grasp. Command targets,
   `holding=None`, a completed close, or a segmentation mask cannot prove transfer.
4. Only after a secure receiving grasp is confirmed may the supporting hand release.
5. Inspect that the object remains held, then withdraw the hands one at a time with clearance.

If support is uncertain, keep both grippers closed and re-observe/re-align safely; do not release
the original support as a diagnostic experiment. A lost detection under occlusion does not prove
an empty grasp. Record which hand has confirmed support and update only affected milestones.

Single-phase example after receiving-hand alignment is inspected:
```python
received = sk.close("left")
print(received)
# Inspect the receiving grasp before any right-hand release.
```
