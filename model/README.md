# Model Directory

Place the pre-trained model file here before running the application:

```
model/fish_disease_classifier_resnet50.h5
```

## About the Model

- **Architecture**: ResNet-50 fine-tuned for fish disease classification
- **Framework**: PyTorch (weights saved via h5py)
- **Input**: 224×224 RGB images (ImageNet normalisation)
- **Classes**: Aeromoniasis, Bacterial Gill Disease, Bacterial Red Disease, Healthy Fish, Parasitic Diseases, Saprolegniasis, White Tail Disease

## Why the `.h5` file is not in this repo

The model file (~90 MB) exceeds GitHub's recommended per-file size. Store it locally or use [Git LFS](https://git-lfs.github.com/) if you need version-controlled model storage.
