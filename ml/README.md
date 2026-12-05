# Training and evaluation data

Nothing here is redistributed; download each set yourself.

| Data | Use | License | Get it |
| --- | --- | --- | --- |
| CLIP ViT-B/32 ONNX (Xenova/clip-vit-base-patch32): `onnx/vision_model_quantized.onnx`, `onnx/text_model_quantized.onnx`, `tokenizer.json` | image + text encoder | MIT | huggingface.co/Xenova/clip-vit-base-patch32 |
| TACO `data/annotations.json` + 640 px images (`flickr_640_url`) saved as `taco/thumbs/<image_id>.jpg` | item head training (70% of photos) and the held-out test (30% of photos, split by md5 of the image id) | CC BY 4.0 | github.com/pedropro/TACO |
| TrashNet `dataset-resized.zip` -> `trashnet/dataset-resized/<class>/` | material-level check on a second domain | MIT | huggingface.co/datasets/garythung/trashnet |
| RealWaste -> `realwaste/realwaste-main/RealWaste/<class>/` | material-level check on a third domain (evaluation only) | CC BY-NC-SA 4.0 | archive.ics.uci.edu/dataset/908/realwaste |

On 2026-12-05, 1,034 of TACO's 1,500 thumbnails were downloadable. Crops whose longer side is under 32 px are skipped, leaving 1,553 crops of 57 TACO categories mapped to Rightbin's 55 items (`site/data/items.json` -> `taco_map`; "Unlabeled litter", "Other plastic" and "Paper straw" are not mapped).

Python: numpy, pillow, onnxruntime, tokenizers.
