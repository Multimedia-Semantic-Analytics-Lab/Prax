import math

import torch
import torch.nn as nn


def expand_t(t, x):
    return t.view(-1, *([1] * (x.ndim - 1)))


class ResBlock(nn.Module):
    def __init__(self, channels, mlp_ratio=1.0):
        super().__init__()
        self.channels = channels
        self.intermediate_size = int(channels * mlp_ratio)

        self.in_ln = nn.LayerNorm(self.channels, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(self.channels, self.intermediate_size),
            nn.SiLU(),
            nn.Linear(self.intermediate_size, self.channels),
        )
        self.ada_ln_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(channels, 3 * channels, bias=True),
        )

    def forward(self, x, y):
        shift_mlp, scale_mlp, gate_mlp = self.ada_ln_modulation(y).chunk(3, dim=-1)
        hidden_states = self.in_ln(x) * (1 + scale_mlp) + shift_mlp
        hidden_states = self.mlp(hidden_states)
        return x + gate_mlp * hidden_states


class FinalLayer(nn.Module):
    def __init__(self, model_channels, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(
            model_channels,
            elementwise_affine=False,
            eps=1e-6,
        )
        self.linear = nn.Linear(model_channels, out_channels, bias=True)
        self.ada_ln_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(model_channels, 2 * model_channels, bias=True),
        )

    def forward(self, x, condition):
        shift, scale = self.ada_ln_modulation(condition).chunk(2, dim=-1)
        x = self.norm_final(x) * (1 + scale) + shift
        return self.linear(x)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0):
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device)
            / half
        )
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        timestep_embedding = self.timestep_embedding(t, self.frequency_embedding_size)
        return self.mlp(timestep_embedding.to(self.mlp[0].weight.dtype))


class NativeLatentEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim, eps=1e-6)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        latent = self.net(self.norm(x))
        inverse_rms = latent.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
        return latent * inverse_rms.to(latent.dtype)


class SimpleMLPAdaLN(nn.Module):
    def __init__(self, input_dim, cond_dim, dim=1536, layers=12, mlp_ratio=1.0):
        super().__init__()
        self.input_dim = input_dim
        self.cond_dim = cond_dim
        self.dim = dim
        self.layers = layers
        self.mlp_ratio = mlp_ratio

        self.time_embed = TimestepEmbedder(dim)
        self.cond_embed = nn.Linear(cond_dim, dim)
        self.input_proj = nn.Linear(input_dim, dim)
        self.res_blocks = nn.ModuleList([ResBlock(dim, mlp_ratio) for _ in range(layers)])
        self.final_layer = FinalLayer(dim, input_dim)

    def forward(self, x, t, condition):
        x = self.input_proj(x)
        condition = self.time_embed(t) + self.cond_embed(condition)
        for block in self.res_blocks:
            x = block(x, condition)
        return self.final_layer(x, condition)


class FlowMatchingHead(nn.Module):
    """Flow-matching head used by the plan predictor.

    ``prediction_type == "x"``: the network output is the clean-latent estimate and the
    velocity is derived as ``v = (x_pred - x_t) / (1 - t)``.
    """

    def __init__(self, input_dim, cond_dim, dim=1536, layers=12, mlp_ratio=1.0,
                 prediction_type: str = "v", t_eps: float = 5e-2):
        super().__init__()
        assert prediction_type in ("v", "x"), prediction_type
        self.input_dim = input_dim
        self.prediction_type = prediction_type
        self.t_eps = float(t_eps)
        self.net = SimpleMLPAdaLN(
            input_dim=input_dim,
            cond_dim=cond_dim,
            dim=dim,
            layers=layers,
            mlp_ratio=mlp_ratio,
        )

    @property
    def dtype(self):
        return self.net.input_proj.weight.dtype

    @property
    def device(self):
        return self.net.input_proj.weight.device

    def _model_output_to_velocity(self, model_output, xt, t):
        if self.prediction_type == "x":
            t_e = expand_t(t, model_output)
            return (model_output - xt) / (1.0 - t_e).clamp_min(self.t_eps)
        return model_output

    @torch.no_grad()
    def sample(
        self,
        condition: torch.Tensor,
        noise: torch.Tensor | None = None,
        cfg_scale: float = 1.0,
        num_sampling_steps: int = 20,
        timesteps_shift: float = 1.0,
    ):
        cfg_multiplier = 2 if cfg_scale > 1.0 else 1
        if condition.shape[0] % cfg_multiplier != 0:
            raise ValueError(
                "CFG sampling expects `condition.shape[0]` to be divisible by the CFG multiplier."
            )
        batch_size = condition.shape[0] // cfg_multiplier
        if noise is None:
            noise = torch.randn(
                batch_size, self.input_dim, device=condition.device, dtype=condition.dtype
            )

        x = noise
        timesteps = torch.linspace(
            0, 1, num_sampling_steps + 1, device=condition.device, dtype=torch.float32
        )[:-1]
        timesteps = timesteps * timesteps_shift / (1.0 + (timesteps_shift - 1.0) * timesteps)
        timesteps = torch.cat(
            [timesteps, torch.ones(1, device=condition.device, dtype=timesteps.dtype)]
        )

        for current_t, next_t in zip(timesteps[:-1], timesteps[1:]):
            condition_input = condition
            model_input = x
            if cfg_multiplier == 2:
                model_input = torch.cat([x, x], dim=0)

            model_input_cast = model_input.to(condition_input.dtype)
            t_expanded = current_t.expand(condition_input.shape[0]).to(condition_input)

            model_output = self.net(model_input_cast, t_expanded, condition_input).to(torch.float32)
            velocity = self._model_output_to_velocity(
                model_output, model_input_cast.to(torch.float32), t_expanded.to(torch.float32)
            )

            if cfg_multiplier == 2:
                cond_velocity, uncond_velocity = torch.chunk(velocity, 2, dim=0)
                velocity = uncond_velocity + cfg_scale * (cond_velocity - uncond_velocity)

            current_t = current_t.view(-1, *([1] * (len(x.shape) - 1))).to(x.device)
            next_t = next_t.view(-1, *([1] * (len(x.shape) - 1))).to(x.device)
            x0 = x - velocity * current_t
            x1 = x + velocity * (1 - current_t)
            x = x0 * (1 - next_t) + x1 * next_t

        return x.to(condition.dtype)
