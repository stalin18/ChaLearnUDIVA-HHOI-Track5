from huggingface_hub import snapshot_download

model_path = snapshot_download(repo_id = "openai/clip-vit-large-patch14-336", local_dir = "model_trace_uni/clip-vit-large-patch14-336")