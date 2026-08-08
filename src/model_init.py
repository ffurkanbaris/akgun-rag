"""Pre-fetch embedding and reranker model repositories into the shared cache."""

from huggingface_hub import snapshot_download
from loguru import logger

from src.config import get_settings


def main() -> None:
    settings = get_settings()
    ignored_artifacts = [
        "onnx/*",
        "openvino/*",
        "*.onnx",
        "*.onnx_data",
        "flax_model.msgpack",
        "tf_model.h5",
        "imgs/*",
    ]
    for model_name in {settings.bge_model_name, settings.bge_reranker_name}:
        logger.info(f"Ensuring model cache is available: {model_name}")
        snapshot_download(
            repo_id=model_name,
            max_workers=2,
            ignore_patterns=ignored_artifacts,
        )
    logger.info("Model cache initialization complete.")


if __name__ == "__main__":
    main()
