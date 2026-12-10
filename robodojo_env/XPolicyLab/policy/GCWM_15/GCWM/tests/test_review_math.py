import json
import math

import pytest

from GCWM.review_math import calculate, spec


def test_review_geometry():
    assert spec()["function"]["name"] == "calculate"
    assert calculate("1000 * dot([.15,.1]-[.12,.2], [1,0])")["value"] == pytest.approx(30)
    assert calculate("degrees(angle([1,0],[0,-1]))")["value"] == pytest.approx(90)
    assert calculate("dist([3,4], [0,0])") == {"value": 5}
    assert calculate("norm([3,4])**2 + cos(pi)") == {"value": 24}
    assert calculate("atan2(1,1)")["value"] == pytest.approx(math.pi / 4)
    assert json.loads(json.dumps(calculate("cross([1,0,0],[0,1,0])"))) == {"value": [0, 0, 1]}


@pytest.mark.parametrize("expression", [
    "robo.move_to()", "open('a')", "__import__('os')", "().__class__", "x = 1", "True",
    "[x for x in range(3)]", "sqrt(1,2)", "sin(x=1)", "1/0", "1e309", "2**999999999",
    "[[1]]", "angle([0,0],[1,0])", "dist([1],[2,3])", "cross([1],[2])",
    str([1]*33), "1+"*110+"1", "1"*1025,
])
def test_rejects_non_numeric_or_unbounded_operations(expression):
    with pytest.raises(ValueError):
        calculate(expression)
