"""
Diagnostic: run ONLY the tokenizer preprocessing sub-graph, in isolation,
and print the actual shape/values of its outputs for a sample sentence.

This helps us see whether input_ids/attention_mask/token_type_ids come out
as [seq_len] (1D, no batch dim) or [batch, seq_len] (2D) -- which is the
likely source of the Gather/shape error in the fused model.
"""

import numpy as np
import onnxruntime as ort
from onnxruntime_extensions import get_library_path

TOKENIZER_ONNX = "./onnx_export/tokenizer_pre.onnx"

so = ort.SessionOptions()
so.register_custom_ops_library(get_library_path())

session = ort.InferenceSession(TOKENIZER_ONNX, sess_options=so)

print("Tokenizer sub-model inputs:", [i.name for i in session.get_inputs()])
print("Tokenizer sub-model outputs:", [o.name for o in session.get_outputs()])

input_name = session.get_inputs()[0].name
text = "wireless mouse"

outputs = session.run(None, {input_name: np.array([text])})

for out_info, val in zip(session.get_outputs(), outputs):
    print(f"\nOutput: {out_info.name}")
    print(f"  shape: {val.shape}")
    print(f"  dtype: {val.dtype}")
    print(f"  value: {val}")