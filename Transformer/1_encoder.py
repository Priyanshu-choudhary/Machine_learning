import torch
import torch.nn as nn

class EncoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()

        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True
        )

        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.ReLU(),
            nn.Linear(4 * d_model, d_model)
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        attn_out, _ = self.attn(x, x, x, attn_mask=mask)
        #1️⃣ Post-LayerNorm
        x = self.norm1(x + self.drop(attn_out))

        ffn_out = self.ffn(x)
        #2️⃣ Post-LayerNorm
        x = self.norm2(x + self.drop(ffn_out))

        return x




#USE of encoder block
x = torch.randn(32, 128, 512)  # (B, seq_len, d_model)
block = EncoderBlock(512, 8)

y = block(x)
print(y.shape)

# OUTPUT (32, 128, 512)
