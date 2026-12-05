---
name: grasp-planning
description: Select contact points and arm roles from RGB and gripper observations in a RoboDojo episode. Record the choice, verify the support and revise it after a slip, role change or handoff.
---

# Choose contacts and arm roles

Inspect the available head and wrist views. If the opening images are missing, use a read-only observation first. Identify the target, usable faces, table support, tool working end, reach and possible collision between the grippers. Estimate where the load may act from visible shape and construction. A silhouette centre or `locate().center_xyz` gives geometry. Mass distribution remains a hypothesis until a small supported lift or tilt supplies evidence.

```mermaid
flowchart TD
    A[Observe target, clearance and usable contacts] --> B{Can one hand do the next stage stably?}
    B -->|Yes| C[Choose single_left or single_right]
    B -->|Unclear| D[Inspect from another view or test close to the support]
    D --> B
    B -->|No| E{What must the second hand do?}
    E -->|Keep a base steady| F[brace]
    E -->|Receive an object| G[handoff]
    E -->|Share an unstable load| H[co_lift]
    C --> I[Record contacts, roles, load hypothesis and check]
    F --> I
    G --> I
    H --> I
    I --> J[Execute a short stage and observe]
    J -->|Slip, tilt or role change| A
    J -->|Stage verified| K[Record what was observed and proceed]
```

In the persistent Python cell, before the first motion, call
`plan_grasp(mode, target, contact, balance, left, right, check, grasp=..., observer=...)` with short strings specific to this stage. Modes are `single_left`, `single_right`, `brace`, `handoff`, and `co_lift`. In `grasp`, name the intended grip or contact and explain its opening and approach. In `observer`, name the free arm, what its wrist must see and how you will verify clearance. When both arms carry or support, describe how you will inspect the work. In `balance`, identify what currently bears the load, what you expect to bear it next and how you will check the transfer. Read-only calls and available dry runs can come first. Revise when the target, support or arm roles change.

- **Choose contact by clearance and support.** Use a small pinch at an accessible edge when depth or room is limited. Use a larger enveloping grasp when the fingers can clear the sides and contact on both sides improves stability. Choose the approach angle, insertion depth and pre-opening from the current view. An aligned target centre still leaves the outer fingertips, finger backs and the held object to check.
- **Choose a push by the desired contact.** A short closed-tip point push can adjust alignment. A sliding push keeps light sideways contact while the object stays on a support. Check the travel corridor and remaining support first. Use a short segment and inspect whether the intended object moved relative to its surroundings. Stop on rolling, jamming or movement of the support.
- **Lift near the support to verify contact.** Check alignment before closing. If contact looks plausible and the vertical corridor is clear, keep the same orientation and grip for a small separate lift. Compare the object with the jaw and support before transporting it sideways. A blocked or questionable motion needs a new view or plan before dependent action.
- **Approach, release, withdraw.** Inspect the approach and withdrawal corridors for the outside of the fingers and the held object. Stop at alignment and check who bears the load. Open in a separate phase once the destination or another hand supports it. Inspect whether the object stays supported and clears the fingers before withdrawing. If the object appears to move with a finger or forearm after opening, pause and inspect the support from a clear view before moving away.

On a long or head-heavy object, inspect the span from the grip to the bulky end. Choose a reachable contact that limits the turning moment and leaves the working end usable. Test near the support. Inspect relative object–jaw motion, rotation and jaw width. If the end swings or slips, lower to a support before regrasping or adding a second contact. For bracing, establish the support before the working hand loads it. For a handoff, keep the donor closed until a separate observation supports the receiver's hold. For a shared lift, check separated reachable contacts and inter-arm clearance before moving the load.

If contact is hard to distinguish, inspect a native wrist view or display a crop from the original frame including the jaws and the target. Keep the corresponding full view for context. Use source-image coordinates for `locate` and `back_project`.

After a test, handoff, release or change in stability, use `observe_grasp(evidence, revise=False)` with what you saw. After a failure, use `observe_grasp(evidence, revise=True, action=..., expected=..., suspected=..., next_change=...)`. Put the actual observation in `evidence`, a tentative explanation in `suspected` and just one adjustment in `next_change`. Submit a revised plan before more motion when needed. After checking that the issue is resolved, call `observe_grasp(evidence, resolves=error_number)` with the new evidence. Entries and cell numbers are written to `grasp-plan.md`.
