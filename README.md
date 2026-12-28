# SeeThrough

Edit a medical image and see how the model's scores change.

SeeThrough runs three open-source classifiers in the browser:

- chest X-ray findings (18 labels)
- skin lesions (malignant or not malignant)
- diabetic retinopathy grade (0 to 4)

You can erase, blur or cover parts of an image, compare the class activation map with the marked area, and view the activations at each stage of the network.

For research and teaching. Not for diagnosis.

## Running locally

    python3 -m http.server

Then open http://localhost:8000. The models do not load if `index.html` is opened directly as a file.

## Files

| Path | Contents |
|---|---|
| `index.html`, `app.css`, `app.js` | Page |
| `types.js` | Settings and sample images for each image type |
| `engine.js` | Model inference |
| `model/` | Models in ONNX format. `head.bin` holds the final layer weights |
| `samples/` | Six images per type, with thumbnails (`-t`) and outlines (`-o`) |
| `lib/` | ONNX Runtime Web 1.24.3 and the font |

## Method

- **Heat map:** class activation map (CAM) from the last layer. Only positive values are shown.
- **Skin heat map:** the model applies layer normalisation before the final layer. The CAM keeps the normalisation scale fixed and uses the difference between the two class logits.
- **Eye heat map:** values outside the eye are hidden, because the model also responds to the black corners.
- **Erase:** the area is filled from its surroundings. Other inpainting methods can give different scores.

## Limitations

- The samples are examples, not an evaluation of the models.
- Edited images can fall outside what the model was trained on, which can also change the score.
- Some samples may be in the models' training data.
- The skin model uses 8-bit weights to reduce the download size. Compared with the original on 102 images, scores differ by 0.003 on average and 0.05 at most.

## Credits

SeeThrough is possible because these authors shared their models and images openly.

| | Model | Images and labels |
|---|---|---|
| Chest | [TorchXRayVision](https://github.com/mlmed/torchxrayvision) `densenet121-res224-all`, Cohen et al., MIDL 2022. CC BY 4.0 | [NIH ChestX-ray](https://nihcc.app.box.com/v/ChestXray-NIHCC), NIH Clinical Center, Wang et al., CVPR 2017 |
| Skin | ConvNeXt-Small, [umairinayat/medical-models](https://huggingface.co/umairinayat/medical-models). MIT | HAM10000, © ViDIR Group, Department of Dermatology, Medical University of Vienna, Tschandl et al., Scientific Data 2018. Outlines: [ISIC 2018 Novice Segmentation masks](https://doi.org/10.34970/387951). Both CC BY-NC |
| Eye | EfficientNet-B0, [ClementP/FundusDRGrading](https://huggingface.co/ClementP/FundusDRGrading-efficientnet_b0). MIT | [IDRiD](https://doi.org/10.3390/data3030025), Porwal et al., Data 2018. CC BY 4.0 |

Changes: models converted to ONNX and stored at reduced precision, images cropped or resized.

Also uses [ONNX Runtime Web](https://onnxruntime.ai) (MIT) and Plus Jakarta Sans (SIL OFL 1.1).

## License

Code: Apache License 2.0. See `LICENSE` and `NOTICE`. Models, images and libraries keep their own licences, listed above. The skin images and outlines are for non-commercial use only.

[Siam Tahsin Bhuiyan](https://siamtbhuiyan.github.io)
