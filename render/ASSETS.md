# Assets used by meadow_v1.py, park_v1.py and moving_v1.py

All files are CC0 (public domain), downloaded once on 2026-11-12 into `data/assets/` (not in git). Poly Haven files are the 2k versions.

| File in `data/assets/` | What | Source | Licence |
|---|---|---|---|
| `polyhaven/meadow_2/meadow_2_2k.hdr` | HDRI "Meadow 2" by Sergej Majboroda: sky and light of meadow-v1 | https://polyhaven.com/a/meadow_2 | CC0 |
| `polyhaven/green_point_park/green_point_park_2k.hdr` | HDRI "Green Point Park" by Greg Zaal and Rico Cilliers: sky and light of park-v1 | https://polyhaven.com/a/green_point_park | CC0 |
| `polyhaven/leafy_grass/leafy_grass_{diff,nor_gl,rough}_2k.jpg` | texture "Leafy Grass" by Charlotte Baglioni (2 m × 2 m): colour, OpenGL normal map, roughness | https://polyhaven.com/a/leafy_grass | CC0 |
| `polyhaven/tree_small_02/` (`tree_small_02_2k.gltf`, `tree_small_02.bin`, `textures/*.jpg`) | model "Tree Small 02" by Rico Cilliers: the tree of park-v1 | https://polyhaven.com/a/tree_small_02 | CC0 |
| `polyhaven/painted_wooden_bench/` (`painted_wooden_bench_2k.gltf`, `painted_wooden_bench.bin`, `textures/*.jpg`) | model "Painted Wooden Bench" by Kirill Sannikov: the bench of park-v1 | https://polyhaven.com/a/painted_wooden_bench | CC0 |
| `polyhaven/grass_medium_01/` (`grass_medium_01_2k.gltf`, `grass_medium_01.bin`, `textures/*.jpg`) | model "Grass Medium 01" by Rob Tuytel and Rico Cilliers: the low grass clumps near the camera in both clips (large, mid and small clumps only) | https://polyhaven.com/a/grass_medium_01 | CC0 |
| `quaternius/Fox.glb` | animated "Fox" by Quaternius, from the Ultimate Animated Animal Pack (actions Walk, Idle, Gallop, ...) | https://poly.pizza/m/Bc97C66HKi (mirror of https://quaternius.com/packs/ultimateanimatedanimals.html) | CC0 |

moving_v1.py (plan 038) adds no files: its second fox is another copy of `quaternius/Fox.glb`, and the ball, pole and crate are Blender primitives.

Download addresses: Poly Haven files come from `https://dl.polyhaven.org/file/ph-assets/...`, the addresses listed by `https://api.polyhaven.com/files/<name>`. The fox came from `https://static.poly.pizza/e18e86df-1692-48d8-ac6e-1e25ab4ad574.glb`. Quaternius' own download (a Google Drive folder) answered "quota exceeded" on 2026-11-12, so the poly.pizza mirror of the same CC0 model was used.

# The plain pair of plan 013 (not from our renderer)

Downloaded on 2026-11-13 from Wikimedia Commons, no account needed; the cut inputs are in `data/prepared/inputs/` (not in git).

| File in `data/prepared/inputs/` | What | Source | Licence |
|---|---|---|---|
| `plain-garden.mp4` | background: seconds 21 to 27 (150 frames, 1280 × 720, 25 fps) of "Lawn sprinkler from Gardena watering a garden in Germany" by Pittigrilli, a handheld phone video of a garden lawn, re-encoded with `ffmpeg -ss 21 -frames:v 150 -c:v libx264 -crf 16` | https://commons.wikimedia.org/wiki/File:Lawn_sprinkler_from_Gardena_watering_a_garden_in_Germany.webm | CC BY-SA 4.0 |
| `plain-person.webm` | object: seconds 49 to 53 (243 frames, 1280 × 720, 59.94 fps) of "100 FREE Jerma985 Green Screen Effects for Your Movie" by Jerma985, a man standing in front of a green screen, cut without re-encoding (`ffmpeg -ss 49 -t 4 -c copy`) | https://commons.wikimedia.org/wiki/File:100_FREE_Jerma985_Green_Screen_Effects_for_Your_Movie.webm | "Copyrighted free use" (released by the author for free use) |

The demo video `data/out/demo/garden.mp4` (plan 016) shows the garden background above, so it carries the same CC BY-SA 4.0 licence and the attribution "Lawn sprinkler from Gardena watering a garden in Germany" by Pittigrilli, Wikimedia Commons. The person footage is not used in any demo: its licence page was never checked; the demo uses the CC0 fox cut out by `prep/object.py` instead.
