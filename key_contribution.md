# Key contribution

The two-pass compositor reuses frozen V-JEPA and DINOv3 encoders with task-specific heads trained on data from a limited set of domains. The dense geometry head uses DINOv3-B features as its input. In a comparison with the same frozen backbone, removing the decoder’s separate RGB branch and retraining lowered depth error on three of four external evaluation panels.

| Dataset | Depth MAE with direct RGB | Depth MAE from features only |
|---|---:|---:|
| KITTI | 3.72 m | 3.51 m |
| TartanGround | 8.08 m | 6.99 m |
| DIODE indoor | 3.50 m | 2.99 m |
| DIODE outdoor | 9.28 m | 9.43 m |

The RGB-conditioned decoder had lower depth MAE on held-out CARLA (2.80 m versus 2.99 m). The feature-only decoder also reduced mean normal error on TartanGround and both DIODE panels. These results support using a feature-only dense head for transfer across the tested domains.
