import os

from bfcl_eval.model_handler.api_inference.openai_completion import OpenAICompletionsHandler
from openai import OpenAI
import httpx


class GLMAPIHandler(OpenAICompletionsHandler):
    def __init__(
        self,
        model_name,
        temperature,
        registry_name,
        is_fc_model,
        **kwargs,
    ) -> None:
        super().__init__(model_name, temperature, registry_name, is_fc_model, **kwargs)
        
        # Use local endpoint utils for flexible endpoint configuration
        from bfcl_eval.model_handler.local_endpoint_utils import get_openai_client_for_service
        
        self.client = get_openai_client_for_service(
            original_api_key_env="GLM_API_KEY",
            original_base_url="https://open.bigmodel.cn/api/paas/v4/",
            service_name="GLM"
        )
