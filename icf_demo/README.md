# Bundled ICF demo

The bundled clips and presenter-camera preset use the 1280×720 joint compositor. Single-frame V-JEPA supplies the fresh 192×2 camera estimate, occlusion context and epoch-25 joint sun/HDR. The worker places the cutout and resolves its visible matte. DINOv3-B encodes the rough composite for the shared depth, normals and materials decoder. The renderer casts the fast ground shadow, relights the cutout and blends the output.

The renderer combines the existing source snapshot from video-compositing commit `fa60523f0b0b2158a4e768a8fc2543c766f22206` with the joint inference code. Git LFS supplies the DINOv3-B snapshot for packaging. Bootstrap verifies both frozen encoders and downloads the public V-JEPA asset. [ICF setup](../docs/ICF_COMPOSITOR.md)

## Asset provenance

| File | Project source |
| --- | --- |
| `encoders/dinov3-vitb16/` | Meta DINOv3 ViT-B/16, frozen snapshot revision `5931719e67bbdb9737e363e781fb0c67687896bc`. [Upstream snapshot](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m/tree/5931719e67bbdb9737e363e781fb0c67687896bc) · [DINOv3 licence](encoders/dinov3-vitb16/LICENSE.md) |
| `assets/fresh_192x2_720p.pt` | `data/heads/camera/runs/arch_sweep_20261130/control_192x2/best.pt`, epoch 10 EMA, 929,860 parameters, SHA-256 prefix `37857d88c017` |
| `assets/jepa_sun_hdr_720p.pt` | `data/heads/lighting/checkpoints/jepa_sun_hdr_720p.pt`, joint sun/HDR epoch 25 |
| `assets/separate_compositor_720p_1x1_icf_e15.pt` | `data/heads/shared/checkpoints/separate_compositor_720p_1x1_icf_e15.pt`, used for the epoch-15 occlusion head |
| `assets/single_frame_visibility_calibration_720p.pt` | `data/heads/occlusion/checkpoints/single_frame_visibility_calibration_720p.pt`, placed visibility refiner |
| `assets/shared_geometry_bc_dinov3_b_feature_only_720p.pt` | `data/heads/shared/checkpoints/shared_geometry_bc_dinov3_b_feature_only_720p.pt`, DINOv3-B shared decoder |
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
| `media/bg_carla_palm_avenue.mp4` | CARLA Town10HD, `data/batch01/backgrounds/bg_t031/cam1/rgb.mp4` |
| `media/bg_carla_pine_clearing.mp4` | CARLA Town07, `data/batch01/backgrounds/bg_t037/cam1/rgb.mp4` |
| `media/fg_carla_sedan.mp4` and `media/fg_carla_sedan_mask.mp4` | CARLA batch01 take `t003`, `fg/cam1/object_on_green.mp4` and `fg/cam1/mask_full.mp4` |
| `media/bg_blender_park.mp4` | The project's Blender park clean plate, `app/article/background.mp4`, rendered by `render/park_v1.py` using [CC0 scene assets](../render/ASSETS.md) |
| `media/bg_blender_studio.mp4` | Five-second loop of the procedural Blender softbox plate `studio/sphere/plate.png` from `data/heads/shared/runs/relight_simple_sources_20261129/` |
| `media/fg_studio_sphere.mp4` and `media/fg_studio_sphere_mask.mkv` | Project Blender sphere from `studio/sphere/uniform/` in the same run, with its exact PNG alpha exported to FFV1 |
| `media/fg_studio_box.mp4` and `media/fg_studio_box_mask.mkv` | Project Blender striped box from `studio/striped_box/uniform/` in the same run. RGB and alpha were scaled together to half size and centered on a 720p canvas. The resized alpha is stored in FFV1. |
| `media/fg_real_cardboard_box.mp4` and `media/fg_real_cardboard_box_mask.mkv` | Filmed cardboard box from PROVE-M scene `M_0020`. [Source notice and licence](media/PROVE-NOTICE.md) |
| `media/fg_real_red_ball.mp4` and `media/fg_real_red_ball_mask.mkv` | Filmed red ball from PROVE-M scene `M_0002`. [Source notice and licence](media/PROVE-NOTICE.md) |
| `media/fg_real_person.mp4` and `media/fg_real_person_mask.mkv` | Filmed person from PROVE-M scene `M_0004`. [Source notice and licence](media/PROVE-NOTICE.md) |
| `media/bg_autumn_park_path.mp4` | Silent eight-second edit starting at 3 seconds from Ferenc Galambos's filmed autumn park path. [Original video](https://www.pexels.com/video/two-people-walking-down-a-path-in-a-park-19341599/) · [Pexels licence](https://www.pexels.com/license/) |

The original camera, expanded occlusion, JEPA geometry, JEPA materials and Poly Haven HDR checkpoints above support presets that select the generic shared-head pipeline.

The original Town02, walker and bin videos match the source project's
`examples/sources.json` hashes and are 180 frames at 640×360 and 30 fps. The
recorded moving background and its track match at 600 frames and 1280×720.
The palm avenue, pine clearing, and sedan pair are native 1280×720 at 30 fps
for 10 seconds. The Blender sphere and striped box use matching RGB and
alpha at their original 1280×720 and 12 fps. The three filmed foreground
pairs are 81 matched RGB and matte frames at 1280×720 and 16 fps. Stage can pair any foreground
with any scene. The autumn park path uses untracked camera placement.
Verify all bundled checkpoints and media from the checkout root:

```bash
(cd icf_demo && sha256sum -c SHA256SUMS)
```
