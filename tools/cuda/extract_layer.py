"""Layer 0 of an encoder graph, cut out as its own model: the residual
stream, the attention and convolution caches, the convolution's frame mask,
attention's mask and the position encoding in; the layer's output
(norm_out's) and both next caches out.

    python -I extract_layer.py ENCODER.onnx OUT.onnx ROWS [--quantised] [--layer L]

Shapes come from ONNX Runtime's symbolic inference at ROWS rows. With
--quantised, the tensors at each of our kernels' boundaries are outputs too,
for tools/reference.py to check each kernel on the graph's own inputs. That
copy is for the CPU reference only: an output TensorRT must write changes
what it fuses. With --layer, layer L: its input the layer before's output,
its caches its own Gathers of the state (encoder_refs.py's); OUT.json names
the cut-out layer's inputs and outputs by what tools/cuda/layer16.py calls
them."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

INPUTS = ["/Slice_output_0", "/Gather_2_output_0", "/Gather_3_output_0", "/Slice_3_output_0",
          "/Slice_4_output_0", "/pos_enc/Slice_output_0"]
OUTPUTS = ["/layers.0/norm_out/LayerNormalization_output_0", "/layers.0/self_attn/Concat_1_output_0",
           "/layers.0/conv/depthwise_conv/Slice_2_output_0"]


def stages(layer: int, quantised: bool = True) -> dict[str, str]:
    """Each kernel's inputs and outputs in ref8, in the layer's order, for
    layer `layer` of the whole encoder (its input is the layer before's
    output). Without `quantised`, the fp32 graph's: each tensor the FP8
    graph quantises, before its quantiser."""
    p = f"/layers.{layer}/"

    def dq(name: str) -> str:
        return f"{p}{name}_output_0" + ("_DequantizeLinear_Output" if quantised else "")

    def out(name: str) -> str:
        return f"{p}{name}_output_0"

    x8 = (f"/layers.{layer - 1}/norm_out/LayerNormalization_output_0" if layer else "/Slice_output_0")
    x8 += "_DequantizeLinear_Output" if quantised else ""
    return {
        "x8": x8,
        "ff1_in": dq("norm_feed_forward1/LayerNormalization"),
        "ff1_h": out("feed_forward1/linear1/MatMul"),
        "ff1_act": dq("feed_forward1/activation/Mul"),
        "ff1_out": out("feed_forward1/linear2/MatMul"),
        "add": out("Add"),
        "res1": dq("Add"),
        "att_in": dq("norm_self_att/LayerNormalization"),
        "q": out("self_attn/linear_q/MatMul"),
        "k": out("self_attn/linear_k/MatMul"),
        "v": out("self_attn/linear_v/MatMul"),
        "pos": out("self_attn/linear_pos/MatMul"),
        "att_ctx": f"{p}self_attn/Reshape_8_output_0" + ("_DequantizeLinear_Output" if quantised else ""),
        "att_out": out("self_attn/linear_out/MatMul"),
        "res2": dq("Add_1"),
        "pw1_in": dq("conv/Transpose"),
        "pw1_out": out("conv/pointwise_conv1/Conv"),
        "glu": out("conv/Where"),
        "dw_out": out("conv/depthwise_conv/Conv"),
        "dw_norm": out("conv/batch_norm/LayerNormalization"),
        "pw2_in": dq("conv/activation/Mul"),
        "pw2_out": out("conv/pointwise_conv2/Conv"),
        "res3": dq("Add_2"),
        "ff2_in": dq("norm_feed_forward2/LayerNormalization"),
        "ff2_h": out("feed_forward2/linear1/MatMul"),
        "ff2_act": dq("feed_forward2/activation/Mul"),
        "ff2_out": out("feed_forward2/linear2/MatMul"),
        "res4": out("Add_3"),
    }


STAGES = stages(0)


def cut(m, layer: int) -> tuple[dict[str, str], dict[str, str]]:
    """Layer `layer`'s inputs and outputs in the whole encoder `m`, by the references' names: its caches the
    graph's own Gathers of the state, at layer 0 as at any other."""
    from encoder_refs import layer_gathers, next_cache
    att = layer_gathers(m, "cache_last_channel")[layer]
    conv = layer_gathers(m, "cache_last_time")[layer]
    p = f"/layers.{layer}/"
    x = f"/layers.{layer - 1}/norm_out/LayerNormalization_output_0" if layer else INPUTS[0]
    return ({"x": x, "att_cache": att, "conv_cache": conv,
             "conv_mask": INPUTS[3], "mask": INPUTS[4], "pos": INPUTS[5]},
            {"out": p + "norm_out/LayerNormalization_output_0", "att_next": next_cache(m, att),
             "conv_next": p + "conv/depthwise_conv/Slice_2_output_0"})

if __name__ == "__main__":
    # Imported here: tools/layer_reference.py reads STAGES from a venv without onnx.
    import onnx
    from onnx.utils import Extractor
    from onnxruntime.tools.symbolic_shape_infer import SymbolicShapeInference

    import json

    src, dst, rows = sys.argv[1], sys.argv[2], int(sys.argv[3])
    quantised = "--quantised" in sys.argv[4:]
    layer = int(sys.argv[sys.argv.index("--layer") + 1]) if "--layer" in sys.argv else 0
    m = onnx.load(src)
    for i in m.graph.input:
        for d in i.type.tensor_type.shape.dim:
            if d.dim_param == "batch":
                d.dim_value = rows
    m = SymbolicShapeInference.infer_shapes(m, auto_merge=True, guess_output_rank=True)
    known = {o for n in m.graph.node for o in n.output}
    ins, outs = cut(m, layer)
    outputs = list(outs.values()) + (list(stages(layer).values()) if quantised else [])
    missing = [n for n in list(ins.values()) + outputs if n not in known]
    if missing:
        raise SystemExit(f"not in {src}: {missing}")
    sub = Extractor(m).extract_model(list(ins.values()), outputs)
    with open(dst + ".json", "w") as f:
        json.dump({"layer": layer, "inputs": ins, "outputs": outs}, f, indent=1)

    def dims(v):
        return [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]

    print("inputs:", [(i.name, dims(i), i.type.tensor_type.elem_type) for i in sub.graph.input])
    print("outputs:", [(o.name, dims(o), o.type.tensor_type.elem_type) for o in sub.graph.output],
          "nodes:", len(sub.graph.node))
    onnx.save_model(sub, dst, save_as_external_data=True, all_tensors_to_one_file=True,
                    location=dst.split("/")[-1] + ".data", size_threshold=1024)
    onnx.checker.check_model(dst)
