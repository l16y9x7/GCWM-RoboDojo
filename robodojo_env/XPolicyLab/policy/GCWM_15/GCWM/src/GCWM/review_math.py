"""Small numeric expression language for independent checks of visual measurements."""

import ast
import math

import numpy as np


def spec():
    return {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "One numeric Python expression with + - * / **, pi and flat vectors. "
                "Use norm, dist, dot, cross, angle(a,b) in radians, degrees, radians, "
                "sin, cos, tan, asin, acos, atan2, sqrt, abs, min or max. "
                "Example: degrees(angle([1,0],[.9,.1]))."
            ),
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "maxLength": 1024}},
                "required": ["expression"],
                "additionalProperties": False,
            },
        },
    }


def _pair(a, b):
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("Expected two vectors of equal length")
    return a, b


def _angle(a, b):
    a, b = _pair(a, b)
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    if not scale or not np.isfinite(scale):
        raise ValueError("Angle needs two nonzero vectors at a finite scale")
    return math.acos(np.clip(np.dot(a, b) / scale, -1., 1.))


def _cross(a, b):
    if a.shape != (3,) or b.shape != (3,):
        raise ValueError("Cross product needs two 3-vectors")
    return np.cross(a, b)


_OPS = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply,
        ast.Div: np.divide, ast.Pow: np.power}
_UNARY = {"norm": np.linalg.norm, "degrees": np.degrees, "radians": np.radians,
          "sin": np.sin, "cos": np.cos, "tan": np.tan, "asin": np.arcsin,
          "acos": np.arccos, "sqrt": np.sqrt, "abs": np.abs}
_BINARY = {"angle": _angle, "dot": lambda a, b: np.dot(*_pair(a, b)), "cross": _cross,
           "dist": lambda a, b: math.dist(*_pair(a, b)), "atan2": np.arctan2}


def _number(node):
    # Convert even integer literals to floats before arithmetic. No sequence
    # repetition, unbounded integer powers, attribute access or name lookup.
    if isinstance(node, ast.Constant) and type(node.value) in (float, int):
        value = node.value
    elif isinstance(node, ast.Name) and node.id == "pi":
        value = math.pi
    elif isinstance(node, (ast.List, ast.Tuple)) and 1 <= len(node.elts) <= 32:
        parts = [_number(x) for x in node.elts]
        if any(x.ndim for x in parts):
            raise ValueError("Use flat vectors")
        value = parts
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _number(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
    elif isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        value = _OPS[type(node.op)](_number(node.left), _number(node.right))
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        name = node.func.id
        args = [_number(x) for x in node.args]
        if name in _UNARY and len(args) == 1:
            value = _UNARY[name](*args)
        elif name in _BINARY and len(args) == 2:
            value = _BINARY[name](*args)
        elif name in ("min", "max") and args:
            value = (np.min if name == "min" else np.max)(args)
        else:
            raise ValueError("Unsupported function or argument count")
    else:
        raise ValueError("Use only numeric expressions and the listed functions")
    result = np.asarray(value, dtype=float)
    if not np.isfinite(result).all():
        raise ValueError("Expected finite numbers")
    return result


def calculate(expression: str) -> dict:
    if not isinstance(expression, str) or len(expression) > 1024:
        raise ValueError("Supply one expression of at most 1024 characters")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 192:
            raise ValueError("Expression too complex")
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            return {"value": _number(tree.body).tolist()}
    except (SyntaxError, ArithmeticError, RecursionError) as exc:
        raise ValueError("Invalid expression or undefined numeric result") from exc
