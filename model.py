import torch
import torchvision.models as models


# Load the pre - trained ViT - B/16 model
vit = models.vit_b_16(weights="IMAGENET1K_V1")

# Set the model to evaluation mode
vit.eval()

print("done")