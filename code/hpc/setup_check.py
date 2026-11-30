"""Helpers for install_env.sh: version print, model downloads, offline check, ready marker."""
import json
import os
import sys

step = sys.argv[1]
PAT = ["*.json", "*.safetensors", "*.txt", "tokenizer*", "*.model", "merges.txt", "vocab.json"]

if step == "versions":
    import sentence_transformers
    import sklearn
    import torch
    import transformers
    import vllm
    assert transformers.__version__.startswith("4.51."), f"transformers {transformers.__version__}: expected 4.51.x"
    print("VERSIONS vllm", vllm.__version__, "torch", torch.__version__, "transformers", transformers.__version__,
          "sklearn", sklearn.__version__, "sentence-transformers", sentence_transformers.__version__, flush=True)
elif step == "download":
    from huggingface_hub import snapshot_download
    print("DL", snapshot_download(os.environ["MODEL_ID"], local_dir=os.environ["MODEL_DIR"], allow_patterns=PAT), flush=True)
    # BERT for LTS / QSB+BERT: canonical repo into a local folder (BERT_CKPT); MiniLM by name
    print("DL", snapshot_download(os.environ["BERT_ID"], local_dir=os.environ["BERT_CKPT"], allow_patterns=PAT), flush=True)
    print("DL", snapshot_download("sentence-transformers/all-MiniLM-L6-v2"), flush=True)
elif step == "offline":
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    AutoTokenizer.from_pretrained(os.environ["BERT_CKPT"])
    AutoModelForSequenceClassification.from_pretrained(os.environ["BERT_CKPT"], num_labels=2)
    SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu").encode(["ok"])
    print("OFFLINE_MODELS_OK", flush=True)
elif step == "ready":
    import torch
    import vllm
    info = {"passed": True, "vllm": vllm.__version__, "torch": torch.__version__, "model_id": os.environ.get("MODEL_ID")}
    with open(sys.argv[2], "w") as f:
        json.dump(info, f, indent=1)
    print("ENV_READY", json.dumps(info), flush=True)
