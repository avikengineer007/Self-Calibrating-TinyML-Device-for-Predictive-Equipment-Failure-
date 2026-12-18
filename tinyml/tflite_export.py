"""Export an INT8Autoencoder to a TFLite v3 (TFL3) FlatBuffer and TFLite Micro C array."""

from __future__ import annotations

from pathlib import Path

import flatbuffers
import numpy as np

from tinyml.anomaly import INT8Autoencoder

# TFLite schema v3 constants
_TFLITE_VERSION = 3
_TENSOR_TYPE_INT32 = 2
_TENSOR_TYPE_INT8 = 9
_BUILTIN_OP_FULLY_CONNECTED = 9
_BUILTIN_OPTIONS_FULLY_CONNECTED = 7
_ACT_NONE = 0
_ACT_RELU = 1


def _build_int32_vec(b: flatbuffers.Builder, vals: list[int]) -> int:
    b.StartVector(4, len(vals), 4)
    for v in reversed(vals):
        b.PrependInt32(int(v))
    return b.EndVector()


def _build_int64_vec(b: flatbuffers.Builder, vals: list[int]) -> int:
    b.StartVector(8, len(vals), 8)
    for v in reversed(vals):
        b.PrependInt64(int(v))
    return b.EndVector()


def _build_float32_vec(b: flatbuffers.Builder, vals: list[float]) -> int:
    b.StartVector(4, len(vals), 4)
    for v in reversed(vals):
        b.PrependFloat32(float(v))
    return b.EndVector()


def _build_offset_vec(b: flatbuffers.Builder, offsets: list[int]) -> int:
    b.StartVector(4, len(offsets), 4)
    for off in reversed(offsets):
        b.PrependUOffsetTRelative(off)
    return b.EndVector()


def _build_buffer(b: flatbuffers.Builder, raw_bytes: bytes | None) -> int:
    data_vec = b.CreateByteVector(raw_bytes) if raw_bytes is not None else None
    b.StartObject(1)
    if data_vec is not None:
        b.PrependUOffsetTRelativeSlot(0, data_vec, 0)
    return b.EndObject()


def _build_qparams(b: flatbuffers.Builder, scales: list[float], zps: list[int]) -> int:
    scale_vec = _build_float32_vec(b, scales)
    zp_vec = _build_int64_vec(b, zps)
    b.StartObject(6)
    b.PrependUOffsetTRelativeSlot(2, scale_vec, 0)
    b.PrependUOffsetTRelativeSlot(3, zp_vec, 0)
    return b.EndObject()


def _build_tensor(
    b: flatbuffers.Builder,
    shape: list[int],
    tensor_type: int,
    buffer_idx: int,
    name: str,
    scales: list[float],
    zps: list[int],
) -> int:
    shape_vec = _build_int32_vec(b, shape)
    name_str = b.CreateString(name)
    qparams = _build_qparams(b, scales, zps)
    b.StartObject(7)
    b.PrependUOffsetTRelativeSlot(0, shape_vec, 0)
    b.PrependInt8Slot(1, tensor_type, 0)
    b.PrependUint32Slot(2, buffer_idx, 0)
    b.PrependUOffsetTRelativeSlot(3, name_str, 0)
    b.PrependUOffsetTRelativeSlot(4, qparams, 0)
    return b.EndObject()


def _build_fc_options(b: flatbuffers.Builder, fused_act: int) -> int:
    b.StartObject(4)
    b.PrependInt8Slot(0, fused_act, 0)
    return b.EndObject()


def _build_operator(
    b: flatbuffers.Builder,
    opcode_idx: int,
    inputs: list[int],
    outputs: list[int],
    fused_act: int,
) -> int:
    in_vec = _build_int32_vec(b, inputs)
    out_vec = _build_int32_vec(b, outputs)
    fc_opts = _build_fc_options(b, fused_act)
    b.StartObject(8)
    b.PrependUint32Slot(0, opcode_idx, 0)
    b.PrependUOffsetTRelativeSlot(1, in_vec, 0)
    b.PrependUOffsetTRelativeSlot(2, out_vec, 0)
    b.PrependUint8Slot(3, _BUILTIN_OPTIONS_FULLY_CONNECTED, 0)
    b.PrependUOffsetTRelativeSlot(4, fc_opts, 0)
    return b.EndObject()


def build_tflite_flatbuffer(ae: INT8Autoencoder) -> bytes:
    """Serialize a fitted INT8Autoencoder into a valid TFLite v3 (`TFL3`) FlatBuffer."""
    if not ae.q_layers_:
        raise RuntimeError("INT8Autoencoder must be fitted before exporting.")

    b = flatbuffers.Builder(4096)

    # Buffer 0 is always the empty sentinel buffer in TFLite
    buffer_offsets: list[int] = [_build_buffer(b, None)]
    tensor_offsets: list[int] = []

    # Input tensor (index 0)
    in_buf_idx = len(buffer_offsets)
    buffer_offsets.append(_build_buffer(b, None))
    tensor_offsets.append(
        _build_tensor(
            b,
            shape=[1, ae.in_dim],
            tensor_type=_TENSOR_TYPE_INT8,
            buffer_idx=in_buf_idx,
            name="input_features",
            scales=[ae.in_scale_],
            zps=[ae.in_zp_],
        )
    )

    op_offsets: list[int] = []
    cur_act_tensor = 0

    for idx, ql in enumerate(ae.q_layers_):
        out_features, in_features = ql.w_int8.shape

        w_buf_idx = len(buffer_offsets)
        buffer_offsets.append(_build_buffer(b, np.ascontiguousarray(ql.w_int8, dtype=np.int8).tobytes()))
        w_tensor_idx = len(tensor_offsets)
        tensor_offsets.append(
            _build_tensor(
                b,
                shape=[out_features, in_features],
                tensor_type=_TENSOR_TYPE_INT8,
                buffer_idx=w_buf_idx,
                name=f"fc{idx+1}_weight",
                scales=[ql.w_scale],
                zps=[0],
            )
        )

        b_buf_idx = len(buffer_offsets)
        buffer_offsets.append(_build_buffer(b, np.ascontiguousarray(ql.b_int32, dtype=np.int32).tobytes()))
        b_tensor_idx = len(tensor_offsets)
        tensor_offsets.append(
            _build_tensor(
                b,
                shape=[out_features],
                tensor_type=_TENSOR_TYPE_INT32,
                buffer_idx=b_buf_idx,
                name=f"fc{idx+1}_bias",
                scales=[ql.in_scale * ql.w_scale],
                zps=[0],
            )
        )

        out_buf_idx = len(buffer_offsets)
        buffer_offsets.append(_build_buffer(b, None))
        out_tensor_idx = len(tensor_offsets)
        tensor_offsets.append(
            _build_tensor(
                b,
                shape=[1, out_features],
                tensor_type=_TENSOR_TYPE_INT8,
                buffer_idx=out_buf_idx,
                name=f"fc{idx+1}_out" if idx < len(ae.q_layers_) - 1 else "output_recon",
                scales=[ql.out_scale],
                zps=[ql.out_zp],
            )
        )

        fused = _ACT_RELU if ql.relu else _ACT_NONE
        op_offsets.append(
            _build_operator(
                b,
                opcode_idx=0,
                inputs=[cur_act_tensor, w_tensor_idx, b_tensor_idx],
                outputs=[out_tensor_idx],
                fused_act=fused,
            )
        )
        cur_act_tensor = out_tensor_idx

    # OperatorCode for FULLY_CONNECTED
    b.StartObject(4)
    b.PrependInt8Slot(0, _BUILTIN_OP_FULLY_CONNECTED, 0)
    b.PrependInt32Slot(2, 1, 1)
    b.PrependInt32Slot(3, _BUILTIN_OP_FULLY_CONNECTED, 0)
    opcode_off = b.EndObject()

    opcodes_vec = _build_offset_vec(b, [opcode_off])
    tensors_vec = _build_offset_vec(b, tensor_offsets)
    ops_vec = _build_offset_vec(b, op_offsets)
    buffers_vec = _build_offset_vec(b, buffer_offsets)
    inputs_vec = _build_int32_vec(b, [0])
    outputs_vec = _build_int32_vec(b, [cur_act_tensor])
    sg_name = b.CreateString("main")

    b.StartObject(5)
    b.PrependUOffsetTRelativeSlot(0, tensors_vec, 0)
    b.PrependUOffsetTRelativeSlot(1, inputs_vec, 0)
    b.PrependUOffsetTRelativeSlot(2, outputs_vec, 0)
    b.PrependUOffsetTRelativeSlot(3, ops_vec, 0)
    b.PrependUOffsetTRelativeSlot(4, sg_name, 0)
    subgraph_off = b.EndObject()
    subgraphs_vec = _build_offset_vec(b, [subgraph_off])

    desc_str = b.CreateString("Self-Calibrating TinyML INT8 Autoencoder")
    b.StartObject(5)
    b.PrependUint32Slot(0, _TFLITE_VERSION, 0)
    b.PrependUOffsetTRelativeSlot(1, opcodes_vec, 0)
    b.PrependUOffsetTRelativeSlot(2, subgraphs_vec, 0)
    b.PrependUOffsetTRelativeSlot(3, desc_str, 0)
    b.PrependUOffsetTRelativeSlot(4, buffers_vec, 0)
    model_off = b.EndObject()

    b.Finish(model_off, file_identifier=b"TFL3")
    return bytes(b.Output())


def export_tflite_micro(
    ae: INT8Autoencoder,
    tflite_path: str | Path,
    c_header_path: str | Path,
    c_source_path: str | Path,
) -> tuple[Path, Path, Path, int]:
    """Write `.tflite` FlatBuffer and TFLite Micro C header/source array."""
    model_bytes = build_tflite_flatbuffer(ae)

    tfl_p = Path(tflite_path)
    tfl_p.parent.mkdir(parents=True, exist_ok=True)
    tfl_p.write_bytes(model_bytes)

    hdr_p = Path(c_header_path)
    hdr_p.parent.mkdir(parents=True, exist_ok=True)
    hdr_p.write_text(
        "#ifndef AE_MODEL_DATA_H\n"
        "#define AE_MODEL_DATA_H\n\n"
        "#include <stdint.h>\n\n"
        "extern const unsigned char g_ae_model_data[];\n"
        "extern const unsigned int g_ae_model_data_len;\n\n"
        "#endif /* AE_MODEL_DATA_H */\n",
        encoding="utf-8",
    )

    hex_lines = []
    for i in range(0, len(model_bytes), 12):
        chunk = ", ".join(f"0x{byte:02x}" for byte in model_bytes[i : i + 12])
        hex_lines.append(f"    {chunk},")
    body = "\n".join(hex_lines)

    src_p = Path(c_source_path)
    src_p.parent.mkdir(parents=True, exist_ok=True)
    src_p.write_text(
        '#include "ae_model_data.h"\n\n'
        "#if defined(__cplusplus)\n"
        "alignas(8)\n"
        "#elif defined(__GNUC__) || defined(__clang__)\n"
        "__attribute__((aligned(8)))\n"
        "#endif\n"
        "const unsigned char g_ae_model_data[] = {\n"
        f"{body}\n"
        "};\n\n"
        f"const unsigned int g_ae_model_data_len = {len(model_bytes)}U;\n",
        encoding="utf-8",
    )
    return tfl_p, hdr_p, src_p, len(model_bytes)
