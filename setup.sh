#!/bin/bash
# Run once on Lightning AI studio
pip install vllm huggingface_hub beautifulsoup4 spacy networkx \
            neo4j tqdm pandas python-dotenv requests matplotlib
python -m spacy download en_core_web_sm
huggingface-cli login
echo "Setup complete. Now run in a separate terminal:"
echo "python -m vllm.entrypoints.openai.api_server \\"
echo "  --model Qwen/Qwen2.5-32B-Instruct-AWQ \\"
echo "  --port 8000 --gpu-memory-utilization 0.85"
