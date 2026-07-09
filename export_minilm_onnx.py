"""
Export sentence-transformers/all-MiniLM-L6-v2 to a single ONNX file that
accepts raw text as input and outputs a 384-dim sentence embedding.

This replicates what Oracle's oml4py/omlutils packages do internally
(tokenizer fused into the graph), using only generic, cross-platform
libraries so it runs on macOS.

Output: ./onnx_export/all-MiniLM-L6-v2.onnx
"""

import os
import onnx
import numpy as np
from onnx import helper, TensorProto
from transformers import AutoTokenizer
from optimum.onnxruntime import ORTModelForFeatureExtraction

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
WORKDIR = "./onnx_export"
BASE_DIR = os.path.join(WORKDIR, "base_model")
FINAL_PATH = os.path.join(WORKDIR, "all-MiniLM-L6-v2.onnx")

os.makedirs(BASE_DIR, exist_ok=True)

# -----------------------------------------------------------------
# Step 1: Export the base transformer to ONNX (token-level output)
# -----------------------------------------------------------------
print("Step 1: exporting base model via optimum...")
model = ORTModelForFeatureExtraction.from_pretrained(MODEL_ID, export=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model.save_pretrained(BASE_DIR)
tokenizer.save_pretrained(BASE_DIR)

base_onnx_path = os.path.join(BASE_DIR, "model.onnx")
base_model = onnx.load(base_onnx_path)

# -----------------------------------------------------------------
# Step 2: Add mean-pooling nodes onto the token-level output
# (mean pooling weighted by attention_mask, same as sentence-transformers)
# -----------------------------------------------------------------
print("Step 2: adding mean-pooling nodes...")

graph = base_model.graph

# Find the token embeddings output (last_hidden_state) and attention_mask input
output_names = [o.name for o in graph.output]
input_names = [i.name for i in graph.input]

token_embeddings_name = output_names[0]      # usually "last_hidden_state"
attention_mask_name = None
for n in input_names:
    if "attention_mask" in n:
        attention_mask_name = n
        break
if attention_mask_name is None:
    raise RuntimeError(f"Could not find attention_mask in inputs: {input_names}")

# Cast attention_mask to float and expand to match embedding dims
#
# NOTE: opset 13+ moved "axes" from a node ATTRIBUTE to a separate INPUT
# tensor for both Unsqueeze and ReduceSum. We create small int64 initializer
# tensors for the axes values and pass them as inputs accordingly.
nodes = []

axis_last = helper.make_tensor("axis_last", TensorProto.INT64, [1], [-1])
axis_seq = helper.make_tensor("axis_seq", TensorProto.INT64, [1], [1])
graph.initializer.append(axis_last)
graph.initializer.append(axis_seq)

nodes.append(helper.make_node(
    "Cast", [attention_mask_name], ["mask_float"], to=TensorProto.FLOAT
))
nodes.append(helper.make_node(
    "Unsqueeze", ["mask_float", "axis_last"], ["mask_unsqueezed"]
))
nodes.append(helper.make_node(
    "Mul", [token_embeddings_name, "mask_unsqueezed"], ["masked_embeddings"]
))
nodes.append(helper.make_node(
    "ReduceSum", ["masked_embeddings", "axis_seq"], ["summed_embeddings"], keepdims=0
))
nodes.append(helper.make_node(
    "ReduceSum", ["mask_unsqueezed", "axis_seq"], ["summed_mask"], keepdims=0
))
# clamp summed_mask to avoid divide-by-zero
clip_min = helper.make_tensor("clip_min", TensorProto.FLOAT, [], [1e-9])
graph.initializer.append(clip_min)
nodes.append(helper.make_node(
    "Clip", ["summed_mask", "clip_min"], ["summed_mask_clamped"]
))
nodes.append(helper.make_node(
    "Div", ["summed_embeddings", "summed_mask_clamped"], ["sentence_embedding"]
))

for node in nodes:
    graph.node.append(node)

# Replace the graph's output with our pooled embedding
new_output = helper.make_tensor_value_info(
    "sentence_embedding", TensorProto.FLOAT, ["batch", 384]
)
del graph.output[:]
graph.output.append(new_output)

pooled_model_path = os.path.join(WORKDIR, "pooled_model.onnx")
onnx.checker.check_model(base_model)
onnx.save(base_model, pooled_model_path)
print(f"  saved intermediate pooled model to {pooled_model_path}")

# -----------------------------------------------------------------
# Step 3: Build a tokenizer preprocessing graph and fuse it with
# the pooled model so the final ONNX file takes raw text as input.
# -----------------------------------------------------------------
print("Step 3: building + fusing tokenizer preprocessing graph...")
from onnxruntime_extensions import gen_processing_models

pre_model, _ = gen_processing_models(
    tokenizer,
    pre_kwargs={"WITH_DEFAULT_INPUTS": True},
)

pre_model_path = os.path.join(WORKDIR, "tokenizer_pre.onnx")
onnx.save(pre_model, pre_model_path)

# -----------------------------------------------------------------
# The tokenizer op outputs 1D tensors (seq_len,) -- no batch dimension.
# The base transformer model expects 2D (batch, seq_len). We patch the
# tokenizer graph to add an Unsqueeze(axis=0) on each relevant output
# before merging, turning (seq_len,) into (1, seq_len).
# -----------------------------------------------------------------
print("  patching tokenizer graph to add batch dimension...")

axis_zero = helper.make_tensor("batch_axis", TensorProto.INT64, [1], [0])
pre_model.graph.initializer.append(axis_zero)

fields_to_batch = ["input_ids", "attention_mask", "token_type_ids"]
new_pre_outputs = []
for out in pre_model.graph.output:
    if out.name in fields_to_batch:
        batched_name = out.name + "_batched"
        pre_model.graph.node.append(helper.make_node(
            "Unsqueeze", [out.name, "batch_axis"], [batched_name]
        ))
        new_out = helper.make_tensor_value_info(
            batched_name, TensorProto.INT64, [1, "seq_len"]
        )
        new_pre_outputs.append(new_out)
    else:
        new_pre_outputs.append(out)

del pre_model.graph.output[:]
for o in new_pre_outputs:
    pre_model.graph.output.append(o)

onnx.save(pre_model, pre_model_path)

pooled_model = onnx.load(pooled_model_path)
pre_model = onnx.load(pre_model_path)

# Map tokenizer outputs -> pooled model inputs by position.
# (Check names printed below if this mapping needs adjusting for your
# transformers/onnxruntime_extensions version.)
pre_outputs = [o.name for o in pre_model.graph.output]
pooled_inputs = [i.name for i in pooled_model.graph.input]
print("  tokenizer outputs:", pre_outputs)
print("  pooled model inputs:", pooled_inputs)

# Map by matching base name (stripping the "_batched" suffix we added above)
# to the pooled model's input name.
io_map = []
for out_name in pre_outputs:
    base_name = out_name.replace("_batched", "")
    if base_name in pooled_inputs:
        io_map.append((out_name, base_name))
print("  io_map (tokenizer_output -> pooled_model_input):", io_map)

missing = [n for n in pooled_inputs if n not in [m[1] for m in io_map]]
if missing:
    raise RuntimeError(
        f"Pooled model expects inputs {missing} that the tokenizer graph "
        f"does not produce. Available tokenizer outputs: {pre_outputs}"
    )

combined = onnx.compose.merge_models(
    pre_model, pooled_model, io_map=io_map
)

os.makedirs(WORKDIR, exist_ok=True)
onnx.save(combined, FINAL_PATH)
print(f"\nDone. Final ONNX file: {FINAL_PATH}")
print("This file should take a single raw-text input and output a 384-dim vector.")