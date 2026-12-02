"""Embodied primitives for SlimRoboHarness (task-agnostic skill surface).

Bind once per episode, then call staged primitives:

```python
import primitives
sk = primitives.bind(robo)
obj = sk.find("red cube")
sk.approach_top("right", obj)
# inspect images, then:
sk.descend_grasp("right", obj)
sk.close("right")
```

Or after ``primitives.bind(robo)``, use module-level helpers:
``primitives.find(...)``, ``primitives.close("right")``, ...
"""

from .api import (
    Skills,
    approach_top,
    bind,
    close,
    descend_grasp,
    find,
    get,
    goto,
    holding,
    home,
    lift,
    open,
    place_at,
    place_on,
    push_along,
    relocalize,
    snapshot,
    use,
)
from .results import Result

__all__ = [
    "Result",
    "Skills",
    "bind",
    "use",
    "get",
    "find",
    "relocalize",
    "goto",
    "approach_top",
    "descend_grasp",
    "close",
    "open",
    "lift",
    "place_at",
    "place_on",
    "push_along",
    "home",
    "holding",
    "snapshot",
]
