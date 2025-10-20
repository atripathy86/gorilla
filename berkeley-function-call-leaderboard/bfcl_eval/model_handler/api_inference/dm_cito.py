import os
from bfcl_eval.constants.enums import ModelStyle
from openai import OpenAI
from bfcl_eval.model_handler.api_inference.mining import MiningHandler

class DMCitoHandler(MiningHandler):
    def __init__(
        self,
        model_name,
        temperature,
        registry_name,
        is_fc_model,
        **kwargs,
    ) -> None:
        super().__init__(model_name, temperature, registry_name, is_fc_model, **kwargs)
        self.model_style = ModelStyle.OPENAI_COMPLETIONS
        
        # ORIGINAL CODE (commented out for OpenAI compatibility):
        # self.client = OpenAI(
        #     base_url=os.getenv("DMCITO_BASE_URL", ""),
        #     api_key=os.getenv("DMCITO_API_KEY"),
        # )
        
        # MODIFIED FOR OPENAI COMPATIBILITY:
        # Use local endpoint utils for flexible endpoint configuration
        from bfcl_eval.model_handler.local_endpoint_utils import get_openai_compatible_config
        
        api_key, base_url = get_openai_compatible_config(
            original_api_key_env="DMCITO_API_KEY",
            original_base_url=os.getenv("DMCITO_BASE_URL", ""),
            service_name="DMCito"
        )
        
        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key,
        )