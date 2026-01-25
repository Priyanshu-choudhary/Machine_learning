import torch

# only gives decimals between 0 and 1
matrix =torch.rand(10,10,3, device=CUDA)
print(matrix)



# Compare with similar ones (super useful)
# torch.rand(...) → random numbers uniformly between 0 and 1
# torch.randint(...) → random integers
# torch.zeros(...) / torch.ones(...) → not random at all 😄
# torch.randint(0, 256, (3, 10, 10), dtype=torch.uint8)
