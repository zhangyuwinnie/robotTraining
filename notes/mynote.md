# backbone
3 channel -> 512 channel, 
从“物理世界”搬运到了“概念世界”，语义增强
象素变少了，空间分辨率降低了
空间换语义

#  resnet
        self.initial_conv = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3), # 224 -> 112
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)      # 112 -> 56
        )

# 总结
min act:

cvae encoding (train only)
    input: qpos(joint), actions
    output: z
    process:
        1. cls, joint, action -> hidden dim 
        2. prepare encoder_input, cat cls, joint, action
        3.pass through bert encoder
            * 不用简单MLP是为了增加self attension的优势，transforer 相当于 self-attention + MLP
        4. take only cls output
        5. z proj -> latent dim
        6. reparameterization trick get z

decoder
    input: z, qpos(joint)
    output: actions
    process:
        1. z -> hidden dim
        2. prepare memory, cat z, joint
        3. prepare query
        3. pass through transformer decoder 
            * 这里是用到cross attension，Q来自query而不是自身
        4. predict actions
