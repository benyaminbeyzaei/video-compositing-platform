# Bundled ICF demo

The bundled fixed, tracked and presenter-camera presets use the 1280×720 joint compositor. Single-frame V-JEPA supplies the fresh 192×2 camera estimate, occlusion context and epoch-25 joint sun/HDR. The worker places the cutout and resolves its visible matte. DINOv3-B encodes the rough composite for the shared depth, normals and materials decoder. The renderer casts the fast ground shadow, relights the cutout and blends the output.

The renderer combines the existing source snapshot from video-compositing commit `fa60523f0b0b2158a4e768a8fc2543c766f22206` with the joint inference code. Bootstrap verifies and stages the frozen V-JEPA and DINOv3-B encoder assets. [ICF setup](../docs/ICF_COMPOSITOR.md)

## Asset provenance

| File | Project source |
| --- | --- |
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

The original camera, expanded occlusion, JEPA geometry, JEPA materials and Poly Haven HDR checkpoints above support presets that select the generic shared-head pipeline.

The five fixed-background and actor videos match the source project's
`examples/sources.json` hashes and are 180 frames at 640×360 and 30 fps. The
ICF moving-background clip and its track match at 600 frames and 1280×720.
Verify all bundled checkpoints and media from the checkout root:

```bash
(cd icf_demo && sha256sum -c SHA256SUMS)
```
