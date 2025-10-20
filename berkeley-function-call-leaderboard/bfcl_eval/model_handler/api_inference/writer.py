import os
import time

from bfcl_eval.constants.enums import ModelStyle
from bfcl_eval.model_handler.api_inference.openai_completion import OpenAICompletionsHandler
from writerai import Writer


class WriterHandler(OpenAICompletionsHandler):
    def __init__(
        self,
        model_name,
        temperature,
        registry_name,
        is_fc_model,
        **kwargs,
    ) -> None:
        super().__init__(model_name, temperature, registry_name, is_fc_model, **kwargs)
        self.model_style = ModelStyle.WRITER
        
        # ORIGINAL CODE (commented out for OpenAI compatibility):
        # self.client = Writer(api_key=os.getenv("WRITER_API_KEY"))
        
        # MODIFIED FOR OPENAI COMPATIBILITY:
        # Use local endpoint utils for flexible endpoint configuration
        from bfcl_eval.model_handler.local_endpoint_utils import should_use_local_endpoint
        
        if should_use_local_endpoint():
            # Use OpenAI client for local endpoint
            from bfcl_eval.model_handler.local_endpoint_utils import get_openai_client_for_service
            self.client = get_openai_client_for_service(
                original_api_key_env="WRITER_API_KEY",
                original_base_url="https://api.writer.com",
                service_name="Writer"
            )
        else:
            # Use original Writer client for cloud API
            self.client = Writer(api_key=os.getenv("WRITER_API_KEY"))

    #### FC methods ####

    def _query_FC(self, inference_data: dict):
        message: list[dict] = inference_data["message"]
        tools = inference_data["tools"]
        inference_data["inference_input_log"] = {"message": repr(message), "tools": tools}

        start_time = time.time()
        if len(tools) > 0:
            api_response = self.client.chat.chat(
                messages=message,
                model=self.model_name,
                temperature=self.temperature,
                tools=tools,
                tool_choice="auto",
            )
        else:
            api_response = self.client.chat.chat(
                messages=message,
                model=self.model_name,
                temperature=self.temperature,
            )
        end_time = time.time()

        return api_response, end_time - start_time
