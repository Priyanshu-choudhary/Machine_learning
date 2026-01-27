import torch
from torch import nn
from torch import optim


# Training data
x = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
y = torch.tensor([[3.0], [5.0], [7.0], [9.0]])



class LinearRegression(nn.Module):
    def __init__(self):
        super().__init__()

        self.linear=nn.Linear(1,1)
    
    def forward(self,x):
        return self.linear(x)
    
model= LinearRegression()
lossfunction=nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.1)

epochs=100

for epoch in range(epochs):
    y_pred=model(x)
    loss=lossfunction(y_pred,y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step() #update the weights


# evaluation
with torch.no_grad():
    test_x = torch.tensor([[5.0]])
    prediction = model(test_x)
    print("Prediction for x=5:", prediction.item())

trainable_params = sum(
    p.numel() for p in model.parameters() if p.requires_grad
)
print(f"Trainable parameters: {trainable_params}")
