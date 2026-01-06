# ACT Codebase Deep Dive: min_act.py vs detr_vae.py

## 1. Backbone: The "Eyes"
- **min_act.py**:
  - **Simplified**: Uses simple `nn.Linear` layers (`joint_proj`, `action_proj`) to project inputs to `hidden_dim`.
  - **No Images**: Assumes inputs are already low-dimensional vectors (like joint states).
  
- **detr_vae.py (Real Deal)**:
  - **ResNet Backbone**: Uses `build_backbone` (likely ResNet18/50) to process image inputs.
  - **Multimodal**: Handles multiple cameras (`self.backbones` is a `ModuleList`).
  - **Projection**: Uses `nn.Conv2d(kernel_size=1)` (`input_proj`) to squash ResNet features (e.g., 512 or 2048 channels) down to the Transformer's `hidden_dim` (e.g., 256).

## 2. Positional Encoding (PE): "Where am I?"
- **min_act.py**:
  - **Missing in Encoder?**: The `_cvae_encoder` concatenates `[CLS, Joint, Actions]` but **does not add Positional Encodings** effectively. 
  - **Decoder**: Uses `self.query_embed` (Learned PE) for the target action sequence, which is standard.

- **detr_vae.py (Real Deal)**:
  - **Explicit Sinusoidal PE**: 
    - Defines `get_sinusoid_encoding_table` manually (using numpy/torch).
    - Creates a `pos_table` buffer for the encoder.
    - **Crucial**: Passes `pos=pos_embed` to the transformer encoder. This is essential for the model to know the order of the action sequence `(a_t, a_t+1, ...)` it is encoding.
  - **2D Spatial PE**: For images, it likely receives 2D positional embeddings from the backbone (standard DETR behavior) to understand spatial structure.

## 3. CVAE Encoder Architecture
- **min_act.py**:
  - Input: `[CLS] + Joint + Actions`
  - **Action Encoding**: Simple `Linear` projection of raw actions.
  
- **detr_vae.py**:
  - Input: `[CLS] + Joint + Actions`
  - **Class Token**: Uses `self.cls_embed` (Embedding layer) instead of `nn.Parameter`.
  - **Permutations**: Heavily uses `.permute()` to match PyTorch's `(Seq, Batch, Feature)` format (though `batch_first` support varies).

## Key Takeaway
`min_act.py` captures the **flow** (CVAE -> Latent -> Decoder) but skips the **perception** (ResNet) and the **temporal/spatial precision** (Positional Encodings). Adding PE to `min_act.py` would be a significant upgrade for correctness even in a toy setting.
