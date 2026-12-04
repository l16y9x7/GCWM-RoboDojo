# Insertion: align before entering the opening

Keep the held object secure. First approach the opening and stop outside it. In a separate call,
place the other arm's camera where it can see the opening and working hand without obstructing
either. Inspect alignment using current views; the commanded TCP pose does not establish alignment
of the object's tip. Account for the offset and orientation between grasp point and held object.

Re-measure when needed, but interpret geometry cautiously: `locate` assumes table-supported upright
objects, and `back_project` may fall back to the table for thin parts. Pixel alignment in one view
does not establish depth. Do not use a mask or nominal centre as proof that an opening is clear.

Once alignment is credible, perform a short Cartesian insertion phase in a separate call, keeping
the gripper command and orientation unless the task explicitly requires a rotation. Inspect after
each phase before increasing insertion depth. If tracking stalls, the pose is partial, or the object
deflects, stop and re-observe; do not blindly repeat the target or push harder. A blocked move is not
a contact-force measurement and cannot prove successful engagement.

Release or withdraw only when the instruction and current evidence justify it. Some tasks require
the object to remain inserted/held; success is not equivalent to opening and homing. Verify the
object's required final state, not only `Move.reached`.

One-phase example, after visually establishing an insertion direction and safe target:
```python
result = sk.goto("right", next_small_target, path="line", keep_hold=True)
print(result)
# End the call; inspect the object and opening before another increment.
```
