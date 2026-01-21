import torch
import torch.nn as nn

fp16 = nn.Linear(10, 10, dtype=torch.float16)   # fp16
fp16 = nn.Linear(10, 10).half()                 # fp16
# or even more explicit (very clear intention)
linear = nn.Linear(4096, 4096, device="cuda", dtype=torch.float16)
# Still perfectly fine – very widely used
linear = nn.Linear(4096, 4096).to(device="cuda", dtype=torch.float16)
# or
linear = nn.Linear(4096, 4096).half().cuda()

fp32 = nn.Linear(10, 10)                        # fp32