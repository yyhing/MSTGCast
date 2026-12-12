import torch
from torch import nn
from .SwinTransformer import StageModule, StageModule_up, StageModule_up_final

class Net(nn.Module):
    """
    input:  [B, frames_in,  128, 128]
    output: [B, frames_out, 128, 128]
    """
    def __init__(
        self,
        input_channel: int,
        output_channel: int,
        hidden_dim: int,
        downscaling_factors=(4, 2, 2, 2),
        layers=(2, 2, 2, 2),
        heads=(3, 6, 12, 24),
        head_dim=32,
        window_size=4,
        relative_pos_embedding=True,
    ):
        super(Net, self).__init__()

        # 128 -> 32
        self.stage1 = StageModule(
            in_channels=input_channel,
            hidden_dimension=hidden_dim,
            layers=layers[0],
            downscaling_factor=downscaling_factors[0],
            num_heads=heads[0],
            head_dim=head_dim,
            window_size=window_size,
            relative_pos_embedding=relative_pos_embedding,
            h_w=[32, 32],
        )

        # 32 -> 16
        self.stage2 = StageModule(
            in_channels=hidden_dim,
            hidden_dimension=hidden_dim * 2,
            layers=layers[1],
            downscaling_factor=downscaling_factors[1],
            num_heads=heads[1],
            head_dim=head_dim,
            window_size=window_size,
            relative_pos_embedding=relative_pos_embedding,
            h_w=[16, 16],
        )

        # 16 -> 8
        self.stage3 = StageModule(
            in_channels=hidden_dim * 2,
            hidden_dimension=hidden_dim * 4,
            layers=layers[2],
            downscaling_factor=downscaling_factors[2],
            num_heads=heads[2],
            head_dim=head_dim,
            window_size=window_size,
            relative_pos_embedding=relative_pos_embedding,
            h_w=[8, 8],
        )

        # 8 -> 4
        self.stage4 = StageModule(
            in_channels=hidden_dim * 4,
            hidden_dimension=hidden_dim * 8,
            layers=layers[3],
            downscaling_factor=downscaling_factors[3],
            num_heads=heads[3],
            head_dim=head_dim,
            window_size=window_size,
            relative_pos_embedding=relative_pos_embedding,
            h_w=[4, 4],
        )

        # ---- up path --------------------------------------------------------
        # 4 -> 8
        self.stage5 = StageModule_up(
            in_channels=hidden_dim * 8,
            hidden_dimension=hidden_dim * 4,
            layers=layers[3],
            upscaling_factor=downscaling_factors[3],
            num_heads=heads[3],
            head_dim=head_dim,
            window_size=window_size,
            relative_pos_embedding=relative_pos_embedding,
            h_w=[8, 8],
        )

        # 8 -> 16
        self.stage6 = StageModule_up(
            in_channels=hidden_dim * 8,
            hidden_dimension=hidden_dim * 2,
            layers=layers[2],
            upscaling_factor=downscaling_factors[2],
            num_heads=heads[2],
            head_dim=head_dim,
            window_size=window_size,
            relative_pos_embedding=relative_pos_embedding,
            h_w=[16, 16],
        )

        # 16 -> 32
        self.stage7 = StageModule_up(
            in_channels=hidden_dim * 4,
            hidden_dimension=hidden_dim * 1,
            layers=layers[1],
            upscaling_factor=downscaling_factors[1],
            num_heads=heads[1],
            head_dim=head_dim,
            window_size=window_size,
            relative_pos_embedding=relative_pos_embedding,
            h_w=[32, 32],
        )

        # 32 -> 128 (最终输出通道 = output_channel)
        self.stage8 = StageModule_up_final(
            in_channels=hidden_dim * 2,
            hidden_dimension=output_channel,
            layers=layers[0],
            upscaling_factor=downscaling_factors[0],
            num_heads=heads[0],
            head_dim=head_dim,
            window_size=window_size,
            relative_pos_embedding=relative_pos_embedding,
            h_w=[128, 128],
        )

    def forward(self, x):
        # x: [B, Fin, 128, 128]
        x1 = self.stage1(x)      # [B,  96, 32, 32]
        x2 = self.stage2(x1)     # [B, 192, 16, 16]
        x3 = self.stage3(x2)     # [B, 384,  8,  8]
        x4 = self.stage4(x3)     # [B, 768,  4,  4]

        x5 = self.stage5(x4, x3) # [B, 768,  8,  8]
        x6 = self.stage6(x5, x2) # [B, 384, 16, 16]
        x7 = self.stage7(x6, x1) # [B, 192, 32, 32]
        x8 = self.stage8(x7)     # [B, Fout, 128, 128]
        return x8
