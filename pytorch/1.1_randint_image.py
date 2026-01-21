import torch
import matplotlib.pyplot as plt

# Generate random image data\

# torch.randint(0,255,(3, 100, 100))
image = torch.randint(low=0, high=256, size=(3, 100, 100))

img_to_show = image.permute(1, 2, 0) # channels first to channels last CWH -> HWC
# Display the image
plt.imshow(img_to_show)
plt.show()