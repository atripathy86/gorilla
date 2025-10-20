import os
from bfcl_eval.model_handler.api_inference.openai_completion import OpenAICompletionsHandler
from openai import OpenAI


class KimiHandler(OpenAICompletionsHandler):
    def __init__(
        self,
        model_name,
        temperature,
        registry_name,
        is_fc_model,
        **kwargs,
    ) -> None:
        super().__init__(model_name, temperature, registry_name, is_fc_model, **kwargs)

        # ORIGINAL CODE (commented out for OpenAI compatibility):
        # self.client = OpenAI(
        #     base_url="https://api.moonshot.cn/v1",
        #     api_key=os.getenv("KIMI_API_KEY"),
        # )

        # MODIFIED FOR OPENAI COMPATIBILITY:
        # Use local endpoint utils for flexible endpoint configuration
        from bfcl_eval.model_handler.local_endpoint_utils import get_openai_client_for_service
        
        self.client = get_openai_client_for_service(
            original_api_key_env="KIMI_API_KEY",
            original_base_url="https://api.moonshot.cn/v1",
            service_name="Kimi"
        )
