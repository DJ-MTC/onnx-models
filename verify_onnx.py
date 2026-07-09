"""
Verify the exported all-MiniLM-L6-v2.onnx file works correctly.

Checks:
1. The model runs and produces the expected output shape (1, 384)
2. Similar sentences get a small cosine distance
3. Dissimilar sentences get a large cosine distance
4. (Optional) Compares against the real sentence-transformers library output
   as a ground-truth check, if it's installed.
"""

import numpy as np
import onnxruntime as ort

ONNX_PATH = "./onnx_export/all-MiniLM-L6-v2.onnx"


def cosine_distance(a, b):
    a = a.flatten()
    b = b.flatten()
    cos_sim = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return 1 - cos_sim


def embed(session, text):
    input_name = session.get_inputs()[0].name
    output_names = [o.name for o in session.get_outputs()]
    embedding_idx = output_names.index("sentence_embedding")
    outputs = session.run(None, {input_name: np.array([text])})
    return outputs[embedding_idx]


def main():
    print(f"Loading {ONNX_PATH} ...")

    # onnxruntime_extensions registers custom ops (tokenizer) globally;
    # we need to load its shared library into the session options.
    from onnxruntime_extensions import get_library_path

    so = ort.SessionOptions()
    so.register_custom_ops_library(get_library_path())

    session = ort.InferenceSession(ONNX_PATH, sess_options=so)

    print("Model inputs:", [i.name for i in session.get_inputs()])
    print("Model outputs:", [o.name for o in session.get_outputs()])

    # --- Test 1: shape check ---
    emb = embed(session, "wireless mouse")
    print(f"\nOutput shape for 'wireless mouse': {emb.shape}")
    assert emb.shape[-1] == 384, f"Expected 384-dim output, got {emb.shape}"
    print("Shape check passed (384-dim)")

    # --- Test 2: similar sentences should be close ---
    pairs = [
        ("wireless mouse", "wireless computer mouse"),
        ("wireless mouse", "chocolate cake"),
        ("laptop stand", "notebook stand"),
        ("laptop stand", "banana bread recipe"),
    ]

    print("\nCosine distance results (lower = more similar):")
    print("-" * 60)
    results = []
    for a, b in pairs:
        emb_a = embed(session, a)
        emb_b = embed(session, b)
        dist = cosine_distance(emb_a, emb_b)
        results.append((a, b, dist))
        print(f"  '{a}'  vs  '{b}'  ->  distance = {dist:.4f}")

    similar_dists = [results[0][2], results[2][2]]
    dissimilar_dists = [results[1][2], results[3][2]]

    print("-" * 60)
    if max(similar_dists) < min(dissimilar_dists):
        print("Similar pairs are clearly closer than dissimilar pairs -- looks correct.")
    else:
        print("WARNING: similar/dissimilar distances overlap or are inverted.")
        print("This suggests something is still wrong with the export "
              "(e.g. a mismatched input, bad pooling, or wrong tokenizer wiring).")

    # --- Test 3 (optional): compare against real sentence-transformers ---
    try:
        from sentence_transformers import SentenceTransformer

        print("\nComparing against real sentence-transformers output...")
        st_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        text = "wireless mouse"
        st_emb = st_model.encode(text)
        onnx_emb = embed(session, text).flatten()

        cos_sim = np.dot(st_emb, onnx_emb) / (
            np.linalg.norm(st_emb) * np.linalg.norm(onnx_emb)
        )
        print(f"Cosine similarity between ST and ONNX output for '{text}': {cos_sim:.4f}")
        if cos_sim > 0.98:
            print("ONNX output matches sentence-transformers closely.")
        else:
            print("WARNING: ONNX output diverges from sentence-transformers. "
                  "Something in the export pipeline may be incorrect.")
    except ImportError:
        print("\n(sentence-transformers not installed -- skipping ground-truth comparison. "
              "Run 'pip install sentence-transformers' to enable this check.)")


if __name__ == "__main__":
    main()