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
"""Tests for ``T.ptx.addr(base, byte_offset)``."""
"""ld.local/st.local take an address inside the local window; a C++ pointer is generic."""

import re

import pytest

import tvm_tirx
from tvm_tirx.backend.cuda.ptx.table import TABLE
from tvm_tirx.ir import CallEffectKind, Op
from tvm_tirx.script import tirx as T
from tvm_tirx.testing import env

TARGET = tvm_tirx.target.Target({"kind": "cuda", "arch": env.cuda_arch() or "sm_90"})
CONVERT = "tvm_builtin_cuda_cvta_generic_to_local("
CARRIERS = {"8": "uint32", "16": "uint16", "32": "uint32", "64": "uint64", "128": "uint128"}
SIGNED = {"8": "int32", "16": "int16", "32": "int32", "64": "int64"}
FLOATS = {"32": "float32", "64": "float64"}


def _cuda_source(func) -> str:
    mod = tvm_tirx.compile(tvm_tirx.IRModule({"main": func}), target=TARGET, pipeline="tirx")
    return mod.mod.imports[0].inspect_source("cuda")


def _kernel_text(func) -> str:
    source = _cuda_source(func)
    return source[source.rindex("__global__") :]


def _types(name):
    slot = next(slot for slot in TABLE[name].slots if slot.name == "type")
    return [ptx_type for ptx_type in slot.choices if ptx_type != "b128"]


def _carrier(ptx_type):
    return {"s": SIGNED, "f": FLOATS}.get(ptx_type[0], CARRIERS)[ptx_type[1:]]


FORMS = [
    (op, vec, ptx_type)
    for op in ("ld", "st")
    for vec in ("", "v2", "v4")
    for ptx_type in _types(op + ("_vec" if vec else ""))
    if not (vec == "v4" and ptx_type.endswith("64"))
]


def _access(op, vec, ptx_type, address, values, **kwargs):
    instruction = T.ptx[".".join(filter(None, (op, "local", vec, ptx_type)))]
    if op == "ld":
        instruction(*values, address, **kwargs)
    else:
        instruction(address, *values, **kwargs)


def _address(pointer, window, author_converts):
    if not author_converts:
        return pointer
    T.ptx.cvta.to.local.u64(window, pointer)
    return window


def test_conversion_is_a_pure_registered_op():
    op = Op.get("tirx.cuda.cvta_generic_to_local")
    assert int(op.get_attr("TCallEffectKind")) == CallEffectKind.Pure.value


@pytest.mark.parametrize("op,vec,ptx_type", FORMS)
def test_every_local_form_converts_a_pointer_once(op, vec, ptx_type):
    count = int(vec[1:] or 1) if vec else 1
    dtype = _carrier(ptx_type)

    def build(author_converts):
        @T.function
        def kernel(out: T.Tensor((32,), "uint32")):
            T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
            array = T.alloc_local((8,), dtype)
            values = T.alloc_local((4,), dtype)
            window = T.alloc_local((1,), "uint64")
            address = _address(array.ptr_to([0]), window[0], author_converts)
            _access(op, vec, ptx_type, address, [values[i] for i in range(count)])

        return _kernel_text(kernel)

    by_pointer, by_author = build(False), build(True)
    assert by_pointer.count(CONVERT) == 1
    assert "cvta_to_local" not in by_pointer
    assert re.search(rf"{op}\w*_local_\w*\(.*{re.escape(CONVERT)}", by_pointer)
    # The author's own conversion is the only one.
    assert CONVERT not in by_author
    assert by_author.count("cvta_to_local_u64(") == 1


def test_helper_offset_predicate_and_prefetch():
    @T.function
    def kernel(out: T.Tensor((32,), "uint32")):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
        lane = T.cuda.lane_id()
        array = T.alloc_local((8,), "uint32")
        value = T.alloc_local((1,), "uint32")
        T.ptx.st.local.u32(T.ptx.addr(array.ptr_to([0]), 8), T.uint32(1))
        T.ptx.ld.local.u32(value[0], array.ptr_to([2]), pred=lane == 0)
        T.ptx.prefetch.local.L1(array.ptr_to([0]))

    source = _cuda_source(kernel)
    assert source.count('asm("cvta.to.local.u64 %0, %1;" : "=l"(address) : "l"(p));') == 1
    assert "st.local.u32 [%0+8], %1;" in source
    assert source[source.rindex("__global__") :].count(CONVERT) == 3


HANDLE = 'T.reinterpret(window[0], ty="handle")'


@pytest.mark.parametrize(
    "bind,address",
    [
        ("", HANDLE),
        ("", f"T.ptx.addr({HANDLE}, 4)"),
        ("", "window[0] + T.uint64(8)"),
        ("p: T.let[T.uint64] = window[0]", "p"),
        (f"p: T.let[T.handle] = {HANDLE}", "p"),
        (f"p: T.let[T.handle] = {HANDLE}", "T.ptx.addr(p, 4)"),
        (f"p = {HANDLE}", "p"),
        (f"p = {HANDLE}", "T.ptx.addr(p, 4)"),
        ("", 'T.reinterpret(T.reinterpret(window[0], ty="int64"), ty="handle")'),
        ("", f"T.if_then_else(lane == 0, {HANDLE}, {HANDLE})"),
        # A handle never says that it is still a generic address: unchanged too.
        ("", 'T.reinterpret(array.ptr_to([0]), ty="handle")'),
    ],
)
def test_a_handle_is_not_converted(bind, address):
    assert CONVERT not in _access_through(bind, address)


@pytest.mark.parametrize(
    "bind,address",
    [
        ("p = array.ptr_to([2])", "p"),
        ("p: T.let = array.ptr_to([2])", "p"),
        ("p = array.ptr_to([2])", "T.ptx.addr(p, 4)"),
        ("", "array.data"),
        ("", 'T.ptr_byte_offset(array.ptr_to([0]), 8, ty=T.Ptr("uint32"))'),
    ],
)
def test_a_typed_pointer_is_converted_once(bind, address):
    assert _access_through(bind, address).count(CONVERT) == 1


def _access_through(bind, address):
    return _kernel_text(
        tvm_tirx.script.from_source(
            f"""@T.function
def kernel(out: T.Tensor((32,), "uint32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    array = T.alloc_local((8,), "uint32")
    window = T.alloc_local((1,), "uint64")
    T.ptx.cvta.to.local_.u64(window[0], array.ptr_to([0]))
    {bind or "pass"}
    T.ptx.st.local_.u32({address}, T.uint32(1))
    out[lane] = array[0]
""",
            {"T": T},
        )
    )


def test_other_spaces_are_unchanged():
    @T.function
    def kernel(src: T.Tensor((32,), "uint32"), dst: T.Tensor((32,), "uint32")):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
        shared = T.alloc_tensor(ty_args=[T.Tensor((32,), "uint32", scope="shared")])
        array = T.alloc_local((8,), "uint32")
        T.ptx.ld.global_.u32(array[0], src.data)
        T.ptx.st.shared.u32(shared.data, array[0])
        T.ptx.ld.u32(array[1], array.ptr_to([0]))
        T.ptx.st.global_.u32(dst.data, array[1])

    source = _cuda_source(kernel)
    assert "to_local" not in source
    assert "cvta.to.local" not in source
    assert source.count("__cvta_generic_to_shared") == 1
