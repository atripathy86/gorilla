import os

from bfcl_eval.model_handler.api_inference.openai_completion import OpenAICompletionsHandler
from openai import OpenAI


class GoGoAgentHandler(OpenAICompletionsHandler):
    def __init__(
        self,
        model_name,
        temperature,
        registry_name,
        is_fc_model,
        **kwargs,
    ) -> None:
        super().__init__(model_name, temperature, registry_name, is_fc_model, **kwargs)
        self.is_fc_model = False

        # ORIGINAL CODE (commented out for OpenAI compatibility):
        # self.client = OpenAI(
        #     base_url="https://api.gogoagent.ai",
        #     api_key=os.getenv("GOGOAGENT_API_KEY"),
        # )

        # MODIFIED FOR OPENAI COMPATIBILITY:
        # Use local endpoint utils for flexible endpoint configuration
        from bfcl_eval.model_handler.local_endpoint_utils import get_openai_client_for_service
        
        self.client = get_openai_client_for_service(
            original_api_key_env="GOGOAGENT_API_KEY",
            original_base_url="https://api.gogoagent.ai",
            service_name="GoGoAgent"
        )
