import os
from typing import Any

from bfcl_eval.model_handler.api_inference.openai_completion import (
    OpenAICompletionsHandler,
)
from openai import OpenAI
from overrides import override


class GrokHandler(OpenAICompletionsHandler):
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
        #     base_url="https://api.x.ai/v1",
        #     api_key=os.getenv("GROK_API_KEY"),
        # )
        
        # MODIFIED FOR OPENAI COMPATIBILITY:
        # Use local endpoint utils for flexible endpoint configuration
        from bfcl_eval.model_handler.local_endpoint_utils import get_openai_client_for_service
        
        self.client = get_openai_client_for_service(
            original_api_key_env="GROK_API_KEY",
            original_base_url="https://api.x.ai/v1",
            service_name="Grok"
        )

    @override
    def _parse_query_response_prompting(self, api_response: Any) -> dict:
        response_data = super()._parse_query_response_prompting(api_response)
        self._add_reasoning_content_if_available_prompting(api_response, response_data)
        return response_data

    @override
    def _parse_query_response_FC(self, api_response: Any) -> dict:
        response_data = super()._parse_query_response_FC(api_response)
        self._add_reasoning_content_if_available_prompting(api_response, response_data)
        return response_data
