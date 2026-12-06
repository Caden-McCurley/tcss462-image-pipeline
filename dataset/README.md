# Benchmark Image Dataset

All three tiers are exported from a single 42 MP full-frame wildlife photograph (Sony a7R II, 16-bit TIFF master of a mallard) to keep image entropy constant across size tiers. The actual image files are hosted in the Amazon S3 `input/` folder rather than committed to Git.

| Tier | Filename | Format | Resolution | File Size |
| :--- | :--- | :--- | :--- | :--- |
| **Small** | `mallard_small.jpg` | JPG (8-bit) | 1920 × 1280 | 449 KiB (~0.44 MiB) |
| **Medium** | `mallard_medium.png` | PNG (8-bit RGB) | 2560 × 1707 | 5.56 MiB |
| **Large** | `mallard_large.png` | PNG (8-bit RGB) | 4096 × 2731 | 12.90 MiB |

**Total Dataset Size:** ~18.90 MiB (3 fixed images)