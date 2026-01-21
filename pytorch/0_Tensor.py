import torch

x = torch.tensor([3.0, 6.0, 9.0],          # vector 1 dim tensor
                               dtype=None, # defaults to None, which is torch.float32 or whatever datatype is passed
                               device=None, # defaults to None, which uses the default tensor type
                               requires_grad=False) # if True, operations performed on the tensor are recorded 
print(x)
print(x.shape)
print(x.ndim)
