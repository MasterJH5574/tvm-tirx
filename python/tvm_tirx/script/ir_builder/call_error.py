# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
"""Complete the errors of failed construction calls with the call and its arguments.

Native code knows neither the user's source nor the names of parameters, but the traceback does.
"""

from __future__ import annotations

import ast
import contextlib
import dis
import inspect
import linecache
import os
import re
import reprlib
from itertools import islice
from types import TracebackType
from typing import Any

import tvm_ffi
from tvm_ffi.dataclasses import MISSING

from tvm_tirx import ir

_FFI = os.path.dirname(os.path.realpath(tvm_ffi.__file__)) + os.sep
_PACKAGE = os.path.dirname(os.path.realpath(ir.__path__[0])) + os.sep
_NATIVE_SUFFIXES = (".cc", ".cpp", ".h", ".pxi", ".pyx", "<unknown>")

_MISMATCH = re.compile(
    r"Mismatched type on argument #(\d+) when calling: `([\w.]+)\(.*`\. "
    r"Expected `(.*)` but got `(.*)`",
    re.DOTALL,
)
# One container layer in the native text, as in `Array[index 1: str]`.
_ITEM = re.compile(r"\w+\[index (\d+): (.*)\]")

_ACCEPTED = {
    "ir.Expr": "an expression or a constant",
    "ir.PrimExpr": "a scalar expression or a number",
    "ir.PrimType": "a data type",
    "Variant<ir.PrimExpr, Array<ir.PrimExpr>>": "a scalar expression, a number or a list of them",
}


def _describe(value: Any) -> str:
    """Describe an argument by its value or by its type."""
    if hasattr(value, "__tvm_ffi_object__"):
        value = value.__tvm_ffi_object__()
    if value is None or isinstance(value, bool | int | float | str):
        return reprlib.repr(value)
    if isinstance(value, list | tuple | tvm_ffi.Array):
        items = [_describe(item) for item in islice(value, 8)]
        return f"[{', '.join(items + ['...'] * (len(value) > 8))}]"
    if isinstance(value, ir.PrimType):
        return f"the data type {value.dtype}"
    if not isinstance(value, ir.Expr):
        return f"an object of type {type(value).__name__}"
    kind = f"the variable '{value.name}'" if isinstance(value, ir.Var) else "an expression"
    return f"{kind} of type {value.ty.dtype if isinstance(value.ty, ir.PrimType) else value.ty}"


def _source(trace: TracebackType) -> tuple[str | None, ast.Call | None]:
    """Return the text of the expression that a frame evaluates, and its tree if it is a call."""
    code = trace.tb_frame.f_code
    lines = linecache.getlines(code.co_filename, trace.tb_frame.f_globals)
    position = (None,) * 4
    if hasattr(code, "co_positions"):  # Python 3.11
        position = next(islice(code.co_positions(), trace.tb_lasti // 2, None), position)
    if not lines or None in position:
        return "".join(lines[trace.tb_lineno - 1 : trace.tb_lineno]).strip() or None, None
    first, last, start, end = position
    lines = [line.encode() for line in lines[first - 1 : last]]
    lines[-1] = lines[-1][:end]
    text = b"".join(lines)[start:].decode()
    try:
        node = ast.parse(f"({text}\n)", mode="eval").body
    except SyntaxError:  # A statement: its first line identifies it.
        return text.partition("\n")[0], None
    return " ".join(text.split()), node if isinstance(node, ast.Call) else None


def _arguments(trace: TracebackType, call: ast.Call | None) -> tuple[dict[str, Any], bool]:
    """Read the arguments of a call from its frame, and tell whether these are all of them.

    A parameter that the function has assigned can hold another value, so it is left out.
    """
    names, varargs, keywords, values = inspect.getargvalues(trace.tb_frame)
    code = trace.tb_frame.f_code
    if code.co_name in ("__enter__", "__exit__"):
        return {}, False
    assigned, steps = set(), list(dis.get_instructions(code))
    loops = any("JUMP" in step.opname and step.argval < step.offset for step in steps)
    for step in steps:
        done = loops or step.offset < trace.tb_lasti
        if done and step.opname.startswith(("STORE_FAST", "STORE_DEREF", "DELETE_")):
            assigned.update(step.argval if isinstance(step.argval, tuple) else (step.argval,))
    if call is None:  # A generated call also passes the location of its source.
        names = [name for name in names if name not in ("loc", "name_loc", "value_loc")]
    elif not any(isinstance(item, ast.Starred) for item in call.args):
        # Leave out the omitted options. A method also receives its object.
        count = min(len(call.args) + 1, code.co_argcount)
        written = [item.arg for item in call.keywords]
        names = [n for i, n in enumerate(names) if i < count or n in written or None in written]
    names += [name for name in (varargs, keywords) if name]
    arguments = {name: values[name] for name in names if name not in assigned}
    complete = len(arguments) == len(names)
    arguments.update(arguments.pop(keywords, {}))
    named = [item.arg for item in call.keywords if item.arg] if call else []
    return arguments, complete and all(name in arguments for name in named)


def _label(function: str, name: str, arguments: dict) -> str:
    """Name an operand of a binary operator by its side, and any other argument by its name."""
    if name not in ("self", "other") or "other" not in arguments or not function.startswith("__"):
        return name
    if function in ("__lt__", "__le__", "__gt__", "__ge__"):  # `1 < a` calls `a.__gt__(1)`.
        return "one operand"
    reflected = function.startswith("__r") and function != "__rshift__"
    return "right operand" if (name == "self") == reflected else "left operand"


def _holders(name: str, value: Any, rejected: Any) -> list[str]:
    """List the arguments, or items of arguments, that are the rejected object."""
    if value is rejected:
        return [name]
    if not isinstance(value, dict | list | tuple):
        return []
    items = value.items() if isinstance(value, dict) else enumerate(value)
    return [hit for key, item in items for hit in _holders(f"{name}[{key!r}]", item, rejected)]


def _explain_mismatch(
    match: re.Match, trace: TracebackType, native: TracebackType, arguments: dict, complete: bool
) -> str | None:
    """Restate a native type mismatch if the native position identifies the argument."""
    position, callee, schema, got = match.groups()
    call = _source(native)[1]
    items = [call.func, *call.args] if call else []
    if call and ast.unparse(call.func).endswith("__init_handle_by_constructor__"):
        items = items[1:]
    items = items[: int(position) + 2]
    if (
        len(items) < int(position) + 2
        # The native function can itself have made the call that failed.
        or ast.unparse(items[0]).rpartition(".")[2] != callee.rpartition(".")[2]
        or any(isinstance(item, ast.Starred) for item in items)
        or not isinstance(items[-1], ast.Name)
    ):
        return None
    name, index = items[-1].id, ""
    value = native.tb_frame.f_locals[name]
    direct = native is trace and arguments.get(name, MISSING) is value
    while item := _ITEM.fullmatch(got):
        if not schema.startswith("Array<"):
            return None
        schema, value, got = schema[6:-1], value[int(item[1])], item[2]
        index += f"[{item[1]}]"
    found = [name + index]
    if not direct:
        # The object went through other names: it must be one argument only. Equal constants
        # are one object in Python, so they do not tell where they came from.
        found = [hit for key, item in arguments.items() for hit in _holders(key, item, value)]
        if not complete or len(found) != 1 or isinstance(value, bool | int | float | None):
            return None
    label = _label(trace.tb_frame.f_code.co_name, found[0], arguments)
    label = label if " " in label else f"'{label}'"
    accepted = _ACCEPTED.get(schema, f"of type {schema}")
    return f"{label} must be {accepted}, but got {_describe(value)}"


def _forwards(trace: TracebackType) -> bool:
    """Whether a frame only passes its arguments on."""
    names, varargs, _, _ = inspect.getargvalues(trace.tb_frame)
    call = _source(trace)[1] if varargs and set(names) <= {"self"} else None
    return call is not None and [ast.unparse(item) for item in call.args] == [f"*{varargs}"]


def _explain(error: BaseException, library: tuple[str, ...]) -> str | None:
    frames, inner = [], 0
    trace = error.__traceback__
    while trace is not None:
        filename = os.path.realpath(trace.tb_frame.f_code.co_filename)
        if not filename.endswith(_NATIVE_SUFFIXES) and not filename.startswith(_FFI):
            frames.append(trace)
            # The innermost caller outside the library made the call that failed.
            inner = inner if filename.startswith(library) else len(frames)
        trace = trace.tb_next
    if inner in (0, len(frames)):
        return None
    source, call = _source(frames[inner - 1])
    while inner + 1 < len(frames) and _forwards(frames[inner]):
        inner += 1
    trace = frames[inner]
    function = trace.tb_frame.f_code.co_name
    arguments, complete = _arguments(trace, call)
    match = _MISMATCH.search(str(error))
    message = match and _explain_mismatch(match, trace, frames[-1], arguments, complete)
    if message and call:
        message = f"{ast.unparse(call.func)}: {message}"
    source = source or f"{function}(...)"
    values = ", ".join(
        f"{label} = {_describe(value)}"
        for name, value in arguments.items()
        if (label := _label(function, name, arguments)) not in ("self", "loc")
        and not any(value is omitted for omitted in (None, False, MISSING, ()))
    )
    return f"{message or error}\n  in `{source}`" + (f", where {values}" if values else "")


def explain_call_error(error: BaseException | None, *, exclude_paths: tuple = ()) -> None:
    """Add the failed call and its arguments to the message of an error, in place.

    Parameters
    ----------
    error : BaseException or None
        An error with its traceback. An error that the caller's own code raised stays as it is.
        A native type mismatch is restated only if its position identifies the argument. Every
        other message keeps its text.
    exclude_paths : tuple of path-like, optional
        Folders of libraries on top of this package. The call is the one that enters them.
    """
    if (
        not isinstance(error, Exception)
        or isinstance(error, AttributeError | KeyError | SyntaxError)
        or len(error.args) != 1
        or not isinstance(error.args[0], str)
        or "\n  in `" in error.args[0]  # Completed in an inner scope.
    ):
        return
    with contextlib.suppress(Exception):  # A failed explanation must not hide the error itself.
        folders = tuple(os.path.join(os.path.realpath(path), "") for path in exclude_paths)
        library = (_PACKAGE, os.path.realpath(contextlib.__file__), *folders)
        error.args = (_explain(error, library) or error.args[0],)
