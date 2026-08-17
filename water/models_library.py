import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# ==========================================
# 0. Focal Loss Implementation
# ==========================================
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.5, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        probs = torch.sigmoid(logits)
        pt = torch.where(targets == 1, probs, 1 - probs)
        alpha_t = torch.where(targets == 1, self.alpha, 1 - self.alpha)
        focal_weight = alpha_t * (1 - pt) ** self.gamma
        loss = focal_weight * bce_loss
        return loss.mean()

# ==========================================
# 1. Feature Squeeze-and-Excitation Attention
# ==========================================
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.act = nn.Mish()
        self.fc2 = nn.Linear(channels // reduction, channels)

    def forward(self, x):
        # x shape: (B, C)
        weight = self.fc1(x)
        weight = self.act(weight)
        weight = torch.sigmoid(self.fc2(weight))
        return x * weight

class ResBlock(nn.Module):
    def __init__(self, in_features, dropout_rate=0.2):
        super().__init__()
        self.fc1 = nn.Linear(in_features, in_features)
        self.ln1 = nn.LayerNorm(in_features)
        self.act1 = nn.Mish()
        self.drop = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(in_features, in_features)
        self.ln2 = nn.LayerNorm(in_features)
        self.act2 = nn.Mish()
        self.se = SEBlock(in_features)

    def forward(self, x):
        residual = x
        out = self.fc1(x)
        out = self.ln1(out)
        out = self.act1(out)
        out = self.drop(out)
        out = self.fc2(out)
        out = self.ln2(out)
        out = self.se(out)
        out = self.act2(out)
        return out + residual

class DeepNeuralNetwork(nn.Module):
    """
    High-Capacity ResNet MLP with Feature Attention & LayerNorm
    """
    def __init__(self, num_features=23, hidden_dims=[256, 512, 256], dropout_rate=0.2):
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Linear(num_features, hidden_dims[0]),
            nn.LayerNorm(hidden_dims[0]),
            nn.Mish(),
            nn.Dropout(dropout_rate)
        )
        
        self.hidden1 = nn.Sequential(
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.LayerNorm(hidden_dims[1]),
            nn.Mish(),
            nn.Dropout(dropout_rate)
        )
        
        self.res_block1 = ResBlock(hidden_dims[1], dropout_rate=dropout_rate)
        self.res_block2 = ResBlock(hidden_dims[1], dropout_rate=dropout_rate)
        
        self.hidden2 = nn.Sequential(
            nn.Linear(hidden_dims[1], hidden_dims[2]),
            nn.LayerNorm(hidden_dims[2]),
            nn.Mish(),
            nn.Dropout(dropout_rate)
        )
        
        self.out_head = nn.Sequential(
            nn.Linear(hidden_dims[2], 64),
            nn.Mish(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        x = self.input_layer(x)
        x = self.hidden1(x)
        x = self.res_block1(x)
        x = self.res_block2(x)
        x = self.hidden2(x)
        logits = self.out_head(x)
        return logits.squeeze(-1)

# ==========================================
# 2. FT-Transformer (Feature Tokenizer Transformer)
# ==========================================
class FeatureTokenizer(nn.Module):
    def __init__(self, num_features, d_token):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_features, d_token))
        self.bias = nn.Parameter(torch.zeros(num_features, d_token))
        nn.init.kaiming_uniform_(self.weight)

    def forward(self, x):
        return x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)

class FTTransformer(nn.Module):
    """
    Feature Tokenizer Transformer with 128-d Token Embeddings & 4 Encoder Blocks
    """
    def __init__(
        self,
        num_features=23,
        d_token=128,
        n_blocks=4,
        n_heads=8,
        d_ffn_factor=2.0,
        dropout=0.2
    ):
        super().__init__()
        self.tokenizer = FeatureTokenizer(num_features, d_token)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_token))
        nn.init.normal_(self.cls_token, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=n_heads,
            dim_feedforward=int(d_token * d_ffn_factor),
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_blocks)
        
        self.head = nn.Sequential(
            nn.LayerNorm(d_token),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_token, 64),
            nn.GELU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        tokens = self.tokenizer(x)
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
        tokens = torch.cat([cls_tokens, tokens], dim=1)
        
        tokens = self.transformer(tokens)
        
        cls_out = tokens[:, 0, :]
        logits = self.head(cls_out)
        return logits.squeeze(-1)
