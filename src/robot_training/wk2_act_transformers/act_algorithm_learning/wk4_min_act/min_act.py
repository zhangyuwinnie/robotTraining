import torch
import torch.nn as nn
import torch.nn.functional as F

class ACT(nn.Module):
    def __init__(self, action_dim=14, joint_dim=14, hidden_dim=256, latent_dim=32, n_heads=8, n_layers=4):
        super().__init__()
        self.action_dim = action_dim
        self.joint_dim = joint_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        
        # --- CVAE Encoder ---
        # 1. CLS Token: A learnable vector
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim))
        
        # 2. Encoders for inputs (Project to hidden_dim)
        # Note: In real ACT, this is a ResNet backbone for images. 
        # Here we simplify and just use Linear layers for "features"
        self.joint_proj = nn.Linear(joint_dim, hidden_dim)
        self.action_proj = nn.Linear(action_dim, hidden_dim)
        
        # 3. BERT Encoder (The "Mixer")
        # Projects [CLS, Joint, Actions] -> [z_mean, z_var]
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=n_heads, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        # 4. Latent Projections
        # Output of [CLS] token -> Mean and LogVar of z
        # Input: hidden_dim (256) -> Output: 2 * latent_dim (2 * 32)
        self.latent_proj = nn.Linear(hidden_dim, 2 * latent_dim) 
        
        # --- Policy Decoder ---
        # 1. z Projection
        # Project z (32) back to hidden_dim (256) to talk to the transformer
        self.z_proj = nn.Linear(latent_dim, hidden_dim)
        
        # 2. Query Embeddings (The "Plates")
        # Let's say we predict 10 steps into the future
        self.query_embed = nn.Parameter(torch.randn(10, hidden_dim))
        
        # 3. Transformer Decoder
        decoder_layer = nn.TransformerDecoderLayer(d_model=hidden_dim, nhead=n_heads, batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=n_layers)
        
        # 4. Action Head (Final prediction)
        self.action_head = nn.Linear(hidden_dim, action_dim)

    def forward(self, qpos, actions=None):
        """
        qpos: [Batch, Joint_Dim] (Current Joint State)
        actions: [Batch, Time, Action_Dim] (Future Actions - Only available during training)
        """
        bs = qpos.shape[0]
        
        # --- 1. CVAE Encoding (Training Only) ---
        if actions is not None:
            mu, logvar, z = self._cvae_encoder(qpos, actions)
        else:
            # Inference: Sample z from N(0, 1)
            # Use latent_dim for sampling size
            z = torch.randn(bs, self.latent_dim).to(qpos.device)
            mu, logvar = None, None

        # --- 2. Policy Decoding ---
        pred_actions = self._policy_decoder(z, qpos, bs)
        
        return pred_actions, mu, logvar

    def _cvae_encoder(self, qpos, actions):
        """
        Encodes (Joint + Actions) -> z
        This is the "Style Encoder"
        """
        bs = qpos.shape[0]
        
        # [Batch, 1, Hidden]
        print('cls_token shape', self.cls_token.shape)
        cls_tokens = self.cls_token.expand(bs, -1, -1) 
        print('cls_tokens shape', cls_tokens.shape)

        print('qpos shape', qpos.shape)        
        # [Batch, 1, Hidden]
        joint_embed = self.joint_proj(qpos).unsqueeze(1) 
        print('joint_embed shape', joint_embed.shape)
        
        # [Batch, Time, Hidden]
        print('actions shape', actions.shape)
        action_embed = self.action_proj(actions) 
        print('action_embed shape', action_embed.shape)
        
        # Concat: [CLS] + Joint + Actions
        encoder_input = torch.cat([cls_tokens, joint_embed, action_embed], dim=1)
        print('encoder_input shape', encoder_input.shape)
        
        # Pass through BERT Encoder
        # [Batch, Seq_Len, Hidden]
        encoder_output = self.encoder(encoder_input)
        print('encoder_output shape', encoder_output.shape)
        
        # Take only [CLS] output (Index 0)
        cls_output = encoder_output[:, 0, :]
        print('cls_output shape', cls_output.shape)
        
        # [Batch, 2 * Latent] -> Split
        latent_info = self.latent_proj(cls_output)
        mu = latent_info[:, :self.latent_dim]
        logvar = latent_info[:, self.latent_dim:]
        
        # Reparameterization Trick
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        print('z shape', z.shape)
        
        return mu, logvar, z
    
    def _policy_decoder(self, z, qpos, bs):
        # --- 2. Policy Decoding ---
        # Decoder Memory: Condition on data (Joint State + z)
        # Note: In real ACT, Memory = Image Features + Joint + z
        # Here we stick to Min-Version: Memory = Joint + z
        
        # [Batch, 1, Hidden]
        # z (latent_dim) -> z_proj -> Hidden (256)
        z_embed = self.z_proj(z).unsqueeze(1)
        joint_embed = self.joint_proj(qpos).unsqueeze(1)

        
        # Memory: [Batch, 2, Hidden]
        memory = torch.cat([z_embed, joint_embed], dim=1)
        
        # Target: Query Embeddings (The "questions")
        # [Batch, 10, Hidden]
        query_input = self.query_embed.unsqueeze(0).expand(bs, -1, -1)
        
        # Pass through Transformer Decoder
        # Output: [Batch, 10, Hidden]
        decoder_output = self.decoder(query_input, memory)
        
        # Predict Actions
        # [Batch, 10, Action_Dim]
        pred_actions = self.action_head(decoder_output)
        
        return pred_actions

    def compute_loss(self, pred_actions, true_actions, mu, logvar):
        """
        Compute L1 Loss and KL Divergence
        pred_actions: [Batch, Time, Action_Dim]
        true_actions: [Batch, Time, Action_Dim]
        mu, logvar: [Batch, Latent_Dim]
        """
        # 1. L1 Loss (Reconstruction)
        # Compare predicted trajectory with ground truth
        l1_loss = F.l1_loss(pred_actions, true_actions)
        
        # 2. KL Divergence (Regularization)
        # Measures how different our z is from N(0, 1)
        # Formula: -0.5 * sum(1 + log_var - mu^2 - var)
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        kl_loss = kl_loss / pred_actions.shape[0] # Normalize by batch size
        
        # Total Loss (Weighted sum)
        # KL weight is a hyperparameter (beta), usually small
        loss = l1_loss + 10 * kl_loss 
        
        return loss, l1_loss, kl_loss

def test_min_act():
    print("Testing Minimal ACT...")
    model = ACT()
    
    # Fake Data
    bs = 2
    time = 10 # ACT usually predicts fixed chunk size (e.g. 100). Here we match query size.
    qpos = torch.randn(bs, 14)
    actions = torch.randn(bs, time, 14) # Ground Truth
    
    print(f"Input QPos: {qpos.shape}")
    print(f"Input Actions: {actions.shape}")
    
    # --- Training Mode ---
    print("\n--- 1. Training Pass ---")
    pred, mu, logvar = model(qpos, actions)
    print(f"Output Pred: {pred.shape}") 
    
    # Calculate Loss
    loss, l1, kl = model.compute_loss(pred, actions, mu, logvar)
    print(f"Total Loss: {loss.item():.4f} (L1: {l1.item():.4f}, KL: {kl.item():.4f})")
    
    # Simulate Optimization
    print("Backward pass...")
    loss.backward()
    print("Gradients computed successfully.")

    # --- Inference Mode ---
    print("\n--- 2. Inference Pass ---")
    # No actions provided, model samples z internally
    pred_inf, _, _ = model(qpos, actions=None)
    print(f"Inference values: {pred_inf[0, 0, :3].detach().numpy()} ...")
    print("Success! Training and Inference loops verified.")

if __name__ == "__main__":
    test_min_act()
