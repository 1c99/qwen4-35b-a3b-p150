# Reference environment

The fp32 reference runs the official Qwen4 modelling code, which is newer than the transformers release the
device stack pins (5.12.1). It runs in its own virtual environment:

```bash
uv venv refenv --python 3.12
uv pip install --python refenv/bin/python --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
uv pip install --python refenv/bin/python \
  "transformers @ git+https://github.com/huggingface/transformers@c7dbc44b01662fbf53f9e39bd0ab1902f3e4a20c" \
  safetensors tiktoken numpy
```

`stream_ref.py` needs about 8 GB of RAM: one decoder layer in fp32 at a time, the bf16 input embedding and the
fp32 LM head. The 41 GB n-gram table is read row by row from the memory-mapped checkpoint.
