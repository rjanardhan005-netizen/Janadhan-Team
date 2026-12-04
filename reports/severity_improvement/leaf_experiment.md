# Experimental orange leaf segmentation

Run python scripts/leaf_eval.py from PhytoSim-AI with NumPy, OpenCV and the existing sibling source corpus. The script reads the source images and manifests in place and writes only inside this project. No GPU, network or runtime service is required.

All 953 CitrusUAT image hashes were matched to the original split manifests (909 train, 15 validation, 29 test). Processed image hashes were verified for each image used. A 20-tree random forest learned from 512 sampled pixels per image on 96 randomly selected training images using BGR, Lab and distance from the horizontal and vertical image center. Seed 4050 controls sampling. This method assumes one centered orange leaf. The model was saved and reloaded before validation. Scores are arithmetic means over images at 256 × 192, with nearest-neighbor mask resizing.

| Split and postprocessing | Mean IoU | Mean Dice |
|---|---:|---:|
| Validation, raw | 0.97178 | 0.98562 |
| Validation, largest filled contour | 0.97391 | 0.98675 |
| Test, largest filled contour | 0.97774 | 0.98873 |

Validation mean IoU selected the largest filled contour. Only this variant was tested. Per-image measurements, training IDs and the model digest are in leaf_metrics.json. The saved forest needs the same feature order and selected contour cleanup in scripts/leaf_eval.py.

These figures measure agreement with automatically thresholded source leaf silhouettes. The study does not establish performance on manually traced leaves, multiple leaves, other crops, new backgrounds, lesions or severity stages. The model remains isolated from production. A numerator for affected area still requires independent lesion evidence.

Source: Gómez-Flores, Garza-Saldaña and Varela-Fuentes, CitrusUAT, Data in Brief 52, 109908 (2024), https://doi.org/10.1016/j.dib.2023.109908.
