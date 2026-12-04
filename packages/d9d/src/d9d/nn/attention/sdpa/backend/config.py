from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


class EagerSdpaBackendConfig(BaseModel):
    """Configuration for the eager backend.

    The eager backend implements attention with explicit PyTorch ops.

    Attributes:
        kind: Discriminator field. Always ``"eager"``.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["eager"] = "eager"


class FlashAttention4SdpaBackendConfig(BaseModel):
    """Configuration for the FlashAttention 4 backend.

    Requires the ``d9d[backend-sdpa-flash-attention-4]`` extra.

    Attributes:
        kind: Discriminator field. Always ``"flash_attention_4"``.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["flash_attention_4"] = "flash_attention_4"


class FlashAttention2SdpaBackendConfig(BaseModel):
    """Configuration for the FlashAttention 2 backend.

    Requires the ``d9d[backend-sdpa-flash-attention-2]`` extra.

    Attributes:
        kind: Discriminator field. Always ``"flash_attention_2"``.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["flash_attention_2"] = "flash_attention_2"


class TorchSdpaBackendConfig(BaseModel):
    """Configuration for the PyTorch backend.

    The backend runs the FlashAttention kernel built into PyTorch. It needs a GPU of compute capability 8.0 or
    higher and ``torch.float16`` or ``torch.bfloat16`` inputs.

    Attributes:
        kind: Discriminator field. Always ``"torch"``.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["torch"] = "torch"


AnySdpaBackendConfig = Annotated[
    FlashAttention4SdpaBackendConfig
    | FlashAttention2SdpaBackendConfig
    | TorchSdpaBackendConfig
    | EagerSdpaBackendConfig,
    Field(discriminator="kind"),
]
