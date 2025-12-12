import torch
import torch.nn as nn


class DishTS(nn.Module):
    """
    DishTS: Distribution Shift via Learnable Estimator
    
    Handles distribution shift between training and test sets by learning
    to predict output statistics from input statistics.
    
    Two strategies:
    - 'residual': Predict adjustment coefficients (α, β)
                  μ_out = μ_in + α, σ_out = σ_in * β
    - 'direct': Directly predict μ_out, σ_out
    """
    
    def __init__(self, num_features: int, strategy: str = 'residual', 
                 hidden_dim: int = 64, eps: float = 1e-5, dropout: float = 0.1):
        """
        Args:
            num_features: Number of features/channels
            strategy: 'residual' or 'direct'
            hidden_dim: Hidden dimension for the predictor MLP
            eps: Small value for numerical stability
            dropout: Dropout rate for the predictor
        """
        super(DishTS, self).__init__()
        self.num_features = num_features
        self.strategy = strategy
        self.eps = eps
        
        # Statistics placeholders (will be set during forward)
        self.mean_in = None
        self.std_in = None
        self.mean_out = None
        self.std_out = None
        
        # Learnable statistics predictor: [B, 2*C] -> [B, 2*C]
        # Input: concatenated [mean, std] for each channel
        # Output: predicted adjustment or output statistics
        self.predictor = nn.Sequential(
            nn.Linear(2 * num_features, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2 * num_features)
        )
        
        # Initialize predictor to identity transformation
        self._init_predictor()
    
    def _init_predictor(self):
        """Initialize predictor to produce identity transformation"""
        # Initialize last layer to produce near-zero outputs
        nn.init.zeros_(self.predictor[-1].weight)
        nn.init.zeros_(self.predictor[-1].bias)
        
        if self.strategy == 'residual':
            # For residual: α=0, β=1 (identity)
            # Set bias of last layer: first half (α) = 0, second half (log(β)) = 0 → β=1
            pass  # Already zeros
    
    def forward(self, x, mode: str):
        """
        Args:
            x: Input tensor [B, L, C] for norm, or [B, pred_len, C] for denorm
            mode: 'norm' for normalization, 'denorm' for denormalization
        
        Returns:
            Transformed tensor with same shape as input
        """
        if mode == 'norm':
            return self._normalize(x)
        elif mode == 'denorm':
            return self._denormalize(x)
        else:
            raise NotImplementedError(f"Mode {mode} not supported")
    
    def _normalize(self, x):
        """
        Normalize input and compute/predict statistics
        
        Args:
            x: [B, L, C]
        Returns:
            x_norm: [B, L, C]
        """
        B, L, C = x.shape
        
        # Compute input statistics over time dimension
        # mean_in, std_in: [B, 1, C]
        self.mean_in = torch.mean(x, dim=1, keepdim=True)  # [B, 1, C]
        self.std_in = torch.sqrt(
            torch.var(x, dim=1, keepdim=True, unbiased=False) + self.eps
        )  # [B, 1, C]
        
        # Normalize
        x_norm = (x - self.mean_in) / self.std_in
        
        # Predict output statistics using learnable predictor
        # Flatten statistics: [B, C] for mean and std each
        mean_in_flat = self.mean_in.squeeze(1)  # [B, C]
        std_in_flat = self.std_in.squeeze(1)    # [B, C]
        
        # Concatenate: [B, 2*C]
        stats_in = torch.cat([mean_in_flat, std_in_flat], dim=1)
        
        # Predict: [B, 2*C]
        stats_pred = self.predictor(stats_in)
        
        if self.strategy == 'residual':
            # First half: α (mean adjustment)
            # Second half: log(β) (std multiplier in log space for stability)
            alpha = stats_pred[:, :C]  # [B, C]
            log_beta = stats_pred[:, C:]  # [B, C]
            beta = torch.exp(log_beta)  # [B, C], ensure positive
            
            # Output statistics
            self.mean_out = (mean_in_flat + alpha).unsqueeze(1)  # [B, 1, C]
            self.std_out = (std_in_flat * beta).unsqueeze(1)      # [B, 1, C]
            
        elif self.strategy == 'direct':
            # Directly predict output statistics
            mean_out_flat = stats_pred[:, :C]  # [B, C]
            std_out_flat = stats_pred[:, C:]   # [B, C]
            
            # Apply softplus to std to ensure positivity
            std_out_flat = torch.nn.functional.softplus(std_out_flat) + self.eps
            
            self.mean_out = mean_out_flat.unsqueeze(1)  # [B, 1, C]
            self.std_out = std_out_flat.unsqueeze(1)    # [B, 1, C]
        
        return x_norm
    
    def _denormalize(self, x_norm):
        """
        Denormalize using predicted output statistics
        
        Args:
            x_norm: [B, pred_len, C] normalized predictions
        Returns:
            x: [B, pred_len, C] denormalized predictions
        """
        if self.mean_out is None or self.std_out is None:
            raise RuntimeError("Must call forward with mode='norm' before denorm")
        
        # Denormalize using predicted output statistics
        x = x_norm * self.std_out + self.mean_out
        
        return x
