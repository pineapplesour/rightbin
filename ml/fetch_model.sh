#!/bin/sh
# Download the int8 CLIP ViT-B/32 vision encoder (MIT, openai/clip-vit-base-patch32 via Xenova ONNX export)
# and split it into <25 MB parts so it can be served from Cloudflare Pages next to the app.
set -e
cd "$(dirname "$0")/../site/model"
URL=https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model_quantized.onnx
SHA=583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299
curl -sL -o vision.onnx "$URL"
echo "$SHA  vision.onnx" | sha256sum -c -
rm -f vision.part*
split -b 22m -d -a 1 vision.onnx vision.part
rm vision.onnx
ls -la
