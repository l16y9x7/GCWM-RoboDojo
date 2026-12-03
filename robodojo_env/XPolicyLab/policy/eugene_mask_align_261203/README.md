# eugene_mask_align_261203

eugene_mask_align_261203 uses the deployed robodojo baseline with camera projection calibrated to each delivered RGB frame. The camera pose is preserved. Full-frame resizing scales the focal lengths and pixel centres for both the head and wrist cameras. Each SAM3 mask is validated against its source frame before geometric measurement.

The policy service loads its own runtime from `src/robodojo`. It accepts one episode per instance and uses the port assigned by XPolicyLab. The transport, model, action interface and environment scoring follow the baseline.
