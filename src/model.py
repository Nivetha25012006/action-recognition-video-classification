import torch
import torch.nn as nn
import torchvision.models as models
import config

class ActionRecognitionModel(nn.Module):
    """Deep Neural Network for video action recognition.
    
    Combines a pre-trained ResNet18 (as a spatial feature extractor) 
    with an LSTM network (to capture temporal dynamics).
    """
    def __init__(
        self, 
        num_classes: int = config.NUM_CLASSES, 
        hidden_size: int = 256, 
        num_lstm_layers: int = 1,
        pretrained: bool = True
    ):
        super(ActionRecognitionModel, self).__init__()
        
        # 1. Spatial Feature Extractor (ResNet18)
        # Load ResNet18 model
        if pretrained:
            # Using modern PyTorch style for loading weights
            resnet_weights = models.ResNet18_Weights.DEFAULT
            self.resnet = models.resnet18(weights=resnet_weights)
        else:
            self.resnet = models.resnet18()
            
        # Freeze ResNet18 weights to prevent training them (Transfer Learning)
        # This speeds up training significantly on CPU and prevents overfitting
        for param in self.resnet.parameters():
            param.requires_grad = False
            
        # Replace the final fully connected layer of ResNet with an Identity layer
        # Output shape of ResNet18 is 512 dimensions
        self.feature_dim = self.resnet.fc.in_features
        self.resnet.fc = nn.Identity()
        
        # 2. Temporal Sequencer (LSTM)
        # input_size matches ResNet's output (512)
        # batch_first=True tells the LSTM that input shape is (Batch, Sequence, Features)
        self.lstm = nn.LSTM(
            input_size=self.feature_dim,
            hidden_size=hidden_size,
            num_layers=num_lstm_layers,
            batch_first=True,
            dropout=0.3 if num_lstm_layers > 1 else 0.0
        )
        
        # 3. Regularization & Normalization layers
        self.bn = nn.BatchNorm1d(hidden_size)
        self.dropout = nn.Dropout(p=0.5)
        
        # 4. Final Classification Layer (Fully Connected)
        self.fc = nn.Linear(hidden_size, num_classes)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape:
               - (BatchSize, SequenceLength, Channels, Height, Width) -> 5D (raw frames)
               - OR (BatchSize, SequenceLength, FeatureDim) -> 3D (cached features)
        Returns:
            Class logits of shape (BatchSize, NumClasses)
        """
        if len(x.shape) == 5:
            batch_size, seq_len, channels, height, width = x.shape
            
            # Collapse batch and sequence dimensions for CNN: (B, T, C, H, W) -> (B * T, C, H, W)
            x_reshaped = x.view(batch_size * seq_len, channels, height, width)
            
            # Extract features for all frames using ResNet (no gradients propagated)
            with torch.no_grad():
                features = self.resnet(x_reshaped)  # Shape: (B * T, 512)
                
            # Reshape features back to sequence format: (B * T, 512) -> (B, T, 512)
            features_seq = features.view(batch_size, seq_len, -1)
            
        elif len(x.shape) == 3:
            # Pre-extracted features: Shape is already (BatchSize, SequenceLength, FeatureDim)
            features_seq = x
            
        else:
            raise ValueError(f"Invalid input tensor shape: {x.shape}. Must be 3D or 5D.")
        
        # Pass features sequence through LSTM
        self.lstm.flatten_parameters() # Optimize memory layout for LSTM weights
        lstm_out, _ = self.lstm(features_seq)
        
        # We take the output at the last time step of the sequence (representing the whole video)
        # last_step_out shape: (BatchSize, HiddenSize)
        last_step_out = lstm_out[:, -1, :]
        
        # Apply Batch Normalization, Dropout, and Classification
        x_bn = self.bn(last_step_out)
        x_drop = self.dropout(x_bn)
        logits = self.fc(x_drop)  # Shape: (BatchSize, NumClasses)
        
        return logits

    def predict_probability(self, x: torch.Tensor) -> torch.Tensor:
        """Helper method that outputs probabilities using Softmax (for inference)."""
        logits = self.forward(x)
        return torch.softmax(logits, dim=-1)

if __name__ == "__main__":
    # Test model shape consistency
    print("Testing ActionRecognitionModel forward pass...")
    model = ActionRecognitionModel(num_classes=5)
    
    # Create dummy tensor representing: Batch=2, Sequence=16, Channels=3, H=224, W=224
    dummy_input = torch.randn(2, 16, 3, 224, 224)
    logits = model(dummy_input)
    
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output logits shape: {logits.shape}")
    assert logits.shape == (2, 5), "Output shape mismatch!"
    print("Model test successful. Outputs match expected shape.")
