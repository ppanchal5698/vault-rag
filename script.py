from fastembed.rerank.cross_encoder import TextCrossEncoder

models = TextCrossEncoder.list_supported_models()
for m in models:
    print(m)