from pydantic_settings import BaseSettings
from pydantic import Field
from typing import List, Optional

class Settings(BaseSettings):
    app_name: str = Field(default="Image Prediction API")
    app_version: str = Field(default="1.0.0")
    app_env: str = Field(default="development")
    debug: bool = Field(default=False)
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)
    workers: int = Field(default=1)
    model_path: str = Field(default="models/model.pt")
    model_version: str = Field(default="1.0.0")
    model_name: str = Field(default="ResNet50-ImageNet")
    device: str = Field(default="cpu")
    max_image_size_mb: int = Field(default=10)
    allowed_extensions: str = Field(default="jpg,jpeg,png,webp")
    input_image_size: int = Field(default=224)
    rate_limit_per_minute: int = Field(default=60)
    rate_limit_batch_per_minute: int = Field(default=10)
    api_key_enabled: bool = Field(default=False)
    api_key_header: str = Field(default="X-API-Key")
    api_keys: str = Field(default="")
    upload_dir: str = Field(default="uploads")
    keep_uploads: bool = Field(default=False)
    log_level: str = Field(default="INFO")
    log_file: Optional[str] = Field(default=None)

    @property
    def allowed_extensions_list(self) -> List[str]:
        return [e.strip().lower() for e in self.allowed_extensions.split(",")]

    @property
    def max_image_size_bytes(self) -> int:
        return self.max_image_size_mb * 1024 * 1024

    @property
    def api_keys_list(self) -> List[str]:
        return [k.strip() for k in self.api_keys.split(",") if k.strip()] if self.api_keys else []

    @property
    def is_production(self) -> bool:
        return self.app_env.lower() == "production"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}

settings = Settings()
