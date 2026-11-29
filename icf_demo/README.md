# Bundled ICF demo

The renderer bundles the `compositor/` and `diffuse/` packages and the shared
`collect/common.py` helper from video-compositing commit `fa60523f0b0b2158a4e768a8fc2543c766f22206`
on the `compositor-icf-demo-source` branch. The default presets use the bundled
camera and expanded occlusion heads for placement and the geometry, materials,
and HDR lighting heads for relighting and cast shadows. The ICF setup provisions the
upstream V-JEPA encoder and its 1.66 GB checkpoint separately. See
[ICF setup](../docs/ICF_COMPOSITOR.md) for deployment and runtime paths.

## Asset provenance

| File | Project source |
| --- | --- |
| `assets/camera.pt` | `data/heads/camera/runs/camhead/head.pt` |
| `assets/expanded_occlusion.pt` | `data/heads/occlusion/runs/occlusion_expanded/occ.pt` |
| `assets/union_8_plus_8_plus_1_720p.pt` | `data/heads/depth_normals/checkpoints/union_8_plus_8_plus_1_720p.pt` |
| `assets/rgb_jepa_720p.pt` | `data/heads/gbuffer_bc/checkpoints/rgb_jepa_720p.pt` |
| `assets/lighting.pt` | `data/heads/lighting/checkpoints/lighting.pt` |
| `media/bg_unseen_town02.mp4` | Project example from Town02 view `head_Town02_xm0000168_yp0010253_zp0000032/cam1` |
| `media/fg_walker.mp4` and `media/fg_walker_mask.mkv` | Project examples from batch01 take `t030`, camera `cam1`, with its complete foreground mask |
| `media/fg_bin.mp4` and `media/fg_bin_mask.mkv` | Project examples from batch01 take `t036`, camera `cam1`, with its complete foreground mask |
| `media/moving-background.mp4` | Project ICF demo encode from `bg_scriptcam_s20261123_c500_rural_149_000/cam1/rgb.mkv` in the scripted camera-motion pilot |
| `media/camera_track.json` | Matching `opencv_c2w` calibration from `data/heads/shared/demos/compositor_world_placement_20261123/camera_track.json` |

The five fixed-background and actor videos match the source project's
`examples/sources.json` hashes and are 180 frames at 640×360 and 30 fps. The
ICF moving-background clip and its track match at 600 frames and 1280×720.
Verify all bundled checkpoints and media from the checkout root:

```bash
(cd icf_demo && sha256sum -c SHA256SUMS)
```
