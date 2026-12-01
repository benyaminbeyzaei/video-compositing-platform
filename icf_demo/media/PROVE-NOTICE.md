# PROVE-Bench foregrounds

Xiaomi Research released the [PROVE-Bench dataset](https://huggingface.co/datasets/xiaomi-research/PROVE-Bench) under [Apache License 2.0](PROVE-APACHE-2.0.txt). The cardboard box, red ball, and person come from PROVE-M scenes `M_0020`, `M_0002`, and `M_0004`, respectively.

The demo exports the filmed RGB and matched annotations as silent 1280×720 clips at 16 fps. RGB uses H.264 with empty areas blacked out. The separate grayscale mattes use lossless FFV1. The clips retain the dataset's image-space motion. The carton and its matte are scaled together to 60% of the source size and centered on the 720p canvas.
