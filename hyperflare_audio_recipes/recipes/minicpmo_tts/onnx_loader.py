# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Minimal pure-Python ONNX protobuf weight extractor with zero external ONNX dependencies.

Parses ONNX ``ModelProto`` -> ``GraphProto`` -> ``TensorProto`` and ``NodeProto`` wire records
directly into PyTorch CPU tensors so ``speech_tokenizer_v2_25hz.onnx`` and ``campplus.onnx``
load into native PyTorch modules without ``onnx`` or ``onnxruntime``.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

# ONNX TensorProto.DataType codes
_ONNX_DTYPE_MAP = {
    1: (np.float32, torch.float32, "f"),
    2: (np.uint8, torch.uint8, "B"),
    3: (np.int8, torch.int8, "b"),
    5: (np.int16, torch.int16, "h"),
    6: (np.int32, torch.int32, "i"),
    7: (np.int64, torch.int64, "q"),
    9: (np.bool_, torch.bool, "?"),
    10: (np.float16, torch.float16, "e"),
    11: (np.float64, torch.float64, "d"),
}


@dataclass(frozen=True)
class OnnxNodeRecord:
    name: str
    op_type: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]


def _read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
    raise ValueError("truncated protobuf varint in ONNX file")


def _skip_field(buf: memoryview, pos: int, wire_type: int) -> int:
    if wire_type == 0:
        _, pos = _read_varint(buf, pos)
        return pos
    if wire_type == 1:
        return pos + 8
    if wire_type == 2:
        length, pos = _read_varint(buf, pos)
        return pos + length
    if wire_type == 5:
        return pos + 4
    raise ValueError(f"unsupported protobuf wire_type {wire_type}")


def _parse_packed_varints(buf: memoryview, signed64: bool = False) -> list[int]:
    out: list[int] = []
    pos = 0
    n = len(buf)
    while pos < n:
        val, pos = _read_varint(buf, pos)
        if signed64 and val >= (1 << 63):
            val -= 1 << 64
        out.append(val)
    return out


def _parse_tensor_proto(buf: memoryview) -> tuple[str, torch.Tensor]:
    dims: list[int] = []
    data_type = 0
    name = ""
    raw_data: memoryview | None = None
    float_data: list[float] = []
    int32_data: list[int] = []
    int64_data: list[int] = []
    double_data: list[float] = []

    pos = 0
    end = len(buf)
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 1:  # dims (int64)
            if wire_type == 0:
                v, pos = _read_varint(buf, pos)
                if v >= (1 << 63):
                    v -= 1 << 64
                dims.append(v)
            elif wire_type == 2:
                ln, pos = _read_varint(buf, pos)
                dims.extend(_parse_packed_varints(buf[pos : pos + ln], signed64=True))
                pos += ln
            else:
                pos = _skip_field(buf, pos, wire_type)
        elif field_num == 2 and wire_type == 0:  # data_type
            data_type, pos = _read_varint(buf, pos)
        elif field_num == 4:  # float_data
            if wire_type == 5:
                float_data.append(struct.unpack_from("<f", buf, pos)[0])
                pos += 4
            elif wire_type == 2:
                ln, pos = _read_varint(buf, pos)
                cnt = ln // 4
                float_data.extend(struct.unpack_from(f"<{cnt}f", buf, pos))
                pos += ln
            else:
                pos = _skip_field(buf, pos, wire_type)
        elif field_num == 5:  # int32_data
            if wire_type == 0:
                v, pos = _read_varint(buf, pos)
                if v >= (1 << 31):
                    v -= 1 << 32
                int32_data.append(int(v))
            elif wire_type == 2:
                ln, pos = _read_varint(buf, pos)
                for v in _parse_packed_varints(buf[pos : pos + ln], signed64=True):
                    if v >= (1 << 31):
                        v -= 1 << 32
                    int32_data.append(int(v))
                pos += ln
            else:
                pos = _skip_field(buf, pos, wire_type)
        elif field_num == 7:  # int64_data
            if wire_type == 0:
                v, pos = _read_varint(buf, pos)
                if v >= (1 << 63):
                    v -= 1 << 64
                int64_data.append(v)
            elif wire_type == 2:
                ln, pos = _read_varint(buf, pos)
                int64_data.extend(_parse_packed_varints(buf[pos : pos + ln], signed64=True))
                pos += ln
            else:
                pos = _skip_field(buf, pos, wire_type)
        elif field_num == 8 and wire_type == 2:  # name
            ln, pos = _read_varint(buf, pos)
            name = bytes(buf[pos : pos + ln]).decode("utf-8")
            pos += ln
        elif field_num == 9 and wire_type == 2:  # raw_data
            ln, pos = _read_varint(buf, pos)
            raw_data = buf[pos : pos + ln]
            pos += ln
        elif field_num == 10:  # double_data
            if wire_type == 1:
                double_data.append(struct.unpack_from("<d", buf, pos)[0])
                pos += 8
            elif wire_type == 2:
                ln, pos = _read_varint(buf, pos)
                cnt = ln // 8
                double_data.extend(struct.unpack_from(f"<{cnt}d", buf, pos))
                pos += ln
            else:
                pos = _skip_field(buf, pos, wire_type)
        else:
            pos = _skip_field(buf, pos, wire_type)

    if data_type not in _ONNX_DTYPE_MAP:
        raise ValueError(f"unsupported ONNX TensorProto data_type {data_type} for {name!r}")
    np_dtype, torch_dtype, _ = _ONNX_DTYPE_MAP[data_type]
    shape = tuple(dims)
    if raw_data is not None:
        arr = np.frombuffer(raw_data, dtype=np_dtype).copy().reshape(shape)
        tensor = torch.from_numpy(arr).to(dtype=torch_dtype)
    elif float_data:
        tensor = torch.tensor(float_data, dtype=torch_dtype).reshape(shape)
    elif int64_data:
        tensor = torch.tensor(int64_data, dtype=torch_dtype).reshape(shape)
    elif int32_data:
        tensor = torch.tensor(int32_data, dtype=torch_dtype).reshape(shape)
    elif double_data:
        tensor = torch.tensor(double_data, dtype=torch_dtype).reshape(shape)
    else:
        tensor = torch.empty(shape, dtype=torch_dtype)
    return name, tensor


def _parse_node_proto(buf: memoryview) -> OnnxNodeRecord:
    inputs: list[str] = []
    outputs: list[str] = []
    name = ""
    op_type = ""
    pos = 0
    end = len(buf)
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 2 and field_num in (1, 2, 3, 4):
            ln, pos = _read_varint(buf, pos)
            text = bytes(buf[pos : pos + ln]).decode("utf-8")
            pos += ln
            if field_num == 1:
                inputs.append(text)
            elif field_num == 2:
                outputs.append(text)
            elif field_num == 3:
                name = text
            elif field_num == 4:
                op_type = text
        else:
            pos = _skip_field(buf, pos, wire_type)
    return OnnxNodeRecord(name=name, op_type=op_type, inputs=tuple(inputs), outputs=tuple(outputs))


def load_onnx_graph(onnx_path: str | Path) -> tuple[dict[str, torch.Tensor], list[OnnxNodeRecord]]:
    """Parse ``GraphProto.initializer`` and ``GraphProto.node`` from an ONNX file."""
    raw = Path(onnx_path).read_bytes()
    mv = memoryview(raw)
    graph_mv: memoryview | None = None
    pos = 0
    end = len(mv)
    while pos < end:
        tag, pos = _read_varint(mv, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 7 and wire_type == 2:  # ModelProto.graph
            ln, pos = _read_varint(mv, pos)
            graph_mv = mv[pos : pos + ln]
            break
        pos = _skip_field(mv, pos, wire_type)
    if graph_mv is None:
        raise ValueError(f"no GraphProto found in {onnx_path}")

    initializers: dict[str, torch.Tensor] = {}
    nodes: list[OnnxNodeRecord] = []
    pos = 0
    end = len(graph_mv)
    while pos < end:
        tag, pos = _read_varint(graph_mv, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 1 and wire_type == 2:  # GraphProto.node
            ln, pos = _read_varint(graph_mv, pos)
            nodes.append(_parse_node_proto(graph_mv[pos : pos + ln]))
            pos += ln
        elif field_num == 5 and wire_type == 2:  # GraphProto.initializer
            ln, pos = _read_varint(graph_mv, pos)
            t_name, tensor = _parse_tensor_proto(graph_mv[pos : pos + ln])
            initializers[t_name] = tensor
            pos += ln
        else:
            pos = _skip_field(graph_mv, pos, wire_type)
    return initializers, nodes


def extract_s3_tokenizer_state_dict(onnx_path: str | Path) -> dict[str, torch.Tensor]:
    """Extract the ``S3TokenizerV2`` PyTorch state_dict from ``speech_tokenizer_v2_25hz.onnx``."""
    initializer_map, nodes = load_onnx_graph(onnx_path)
    weights_dict: dict[str, torch.Tensor] = {}
    for node in nodes:
        for input_name in node.inputs:
            if input_name not in initializer_map:
                continue
            ln_bias_name: str | None = None
            ln_weight_name: str | None = None
            tensor = initializer_map[input_name]
            if input_name in ("onnx::Conv_1519", "encoders.conv1.weight", "onnx::Conv_2216"):
                weight_name = "encoder.conv1.weight"
            elif input_name in ("onnx::Conv_1520", "encoders.conv1.bias", "onnx::Conv_2217"):
                weight_name = "encoder.conv1.bias"
            elif input_name in ("onnx::Conv_1521", "encoders.conv2.weight", "onnx::Conv_2218"):
                weight_name = "encoder.conv2.weight"
            elif input_name in ("onnx::Conv_1522", "encoders.conv2.bias", "onnx::Conv_2219"):
                weight_name = "encoder.conv2.bias"
            elif input_name == "encoders.positional_embedding":
                weight_name = "encoder.positional_embedding"
            elif input_name == "quantizer.project_in.bias":
                weight_name = "quantizer.codebook.project_down.bias"
            elif input_name == "onnx::MatMul_2536":
                weight_name = "quantizer.codebook.project_down.weight"
            elif node.op_type == "LayerNormalization":
                ln_name = node.name.replace("/LayerNormalization", "")
                ln_weight_name = ln_name + ".weight"
                ln_bias_name = ln_name + ".bias"
            else:
                weight_name = node.name
            if ln_weight_name is not None and ln_bias_name is not None:
                weights_dict[ln_weight_name] = initializer_map[node.inputs[1]].clone()
                weights_dict[ln_bias_name] = initializer_map[node.inputs[2]].clone()
            else:
                t_copy = tensor.clone()
                if t_copy.ndim > 2 or weight_name == "encoder.positional_embedding":
                    weights_dict[weight_name] = t_copy
                else:
                    weights_dict[weight_name] = t_copy.t().contiguous()

    renamed: dict[str, torch.Tensor] = {}
    for k, val in weights_dict.items():
        if "quantizer" in k:
            if k == "/quantizer/rq/model/layers.0/_codebook/Pow_1":
                renamed["quantizer.codebook.embed"] = val
            elif "project_down" in k:
                renamed[k] = val
        elif "positional_embedding" in k or "conv" in k:
            renamed[k] = val
        elif "blocks" in k:
            new_k = (
                k[1:]
                .replace("/", ".")
                .replace("MatMul", "weight")
                .replace("Add_1", "bias")
                .replace("Mul", "weight")
                .replace("Add", "bias")
                .replace("mlp.mlp", "mlp")
                .replace("fsmn_block.Conv", "fsmn_block.weight")
            )
            renamed[f"encoder.{new_k}"] = val
    # AudioEncoderV2 uses rotary embeddings and FSQCodebook computes integer codes analytically;
    # filter out unused positional_embedding or Pow_1 if present.
    renamed.pop("encoder.positional_embedding", None)
    renamed.pop("quantizer.codebook.embed", None)
    return renamed


def extract_campplus_state_dict(onnx_path: str | Path) -> dict[str, torch.Tensor]:
    """Extract the ``CampPlusSpeakerEncoder`` PyTorch state_dict from ``campplus.onnx``.

    In ``campplus.onnx``, ONNX constant-folding fused several ``Conv + BatchNorm`` pairs into
    single ``Conv`` nodes with ``onnx::Conv_XXXX`` weight and bias initializers while preserving
    each PyTorch module path in ``node.name`` (for example ``/head/conv1/Conv`` or
    ``/xvector/block1/tdnnd1/linear1/Conv``). Mapping each ``Conv`` node's path back to
    ``<module_path>.weight`` and ``<module_path>.bias`` recovers the exact fused parameters.
    """
    initializer_map, nodes = load_onnx_graph(onnx_path)
    sd: dict[str, torch.Tensor] = {}
    for name, tensor in initializer_map.items():
        if not name.startswith("onnx::"):
            sd[name] = tensor.clone()

    for node in nodes:
        if node.op_type == "Conv" and node.name.startswith("/"):
            # Example: "/head/layer1/layer1.0/conv1/Conv" -> "head.layer1.0.conv1"
            # Example: "/xvector/block1/tdnnd1/linear1/Conv" -> "xvector.block1.tdnnd1.linear1"
            parts = [p for p in node.name.strip("/").split("/") if p != "Conv"]
            clean_parts: list[str] = []
            for p in parts:
                if clean_parts and p.startswith(clean_parts[-1] + "."):
                    clean_parts[-1] = p
                else:
                    clean_parts.append(p)
            prefix = ".".join(clean_parts)
            w_name = node.inputs[1]
            if w_name in initializer_map:
                sd[f"{prefix}.weight"] = initializer_map[w_name].clone()
            if len(node.inputs) >= 3 and node.inputs[2] in initializer_map:
                sd[f"{prefix}.bias"] = initializer_map[node.inputs[2]].clone()
    return sd
