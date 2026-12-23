from enum import Enum
from typing import ClassVar
from pydantic import BaseModel, ConfigDict

class LlmServers(Enum): # Alphabetical Order
    ANTHROPIC = 'anthropic'
    GOOGLE = 'google'
    GROQ = 'groq'
    OLLAMA = 'ollama'
    OPENAI = 'openai'
    OPENROUTER = 'openrouter'
    VLLM = 'vllm'

class ModelNames(Enum): # Most used model names in alphabetical order
    """
    * Same model can be served under different names on different platforms
    *
    * e.g. gpt-oss-120b is named as:
        * openai/gpt-oss-120b on Groq
        * gpt-oss:120b-cloud on Ollama Cloud
    """
    DEEPSEEK_V_3_2 = 'deepseek-v3.2'
    DEEPSEEK_V_4_FLASH = 'deepseek-v4-flash'
    DEEPSEEK_V_4_FLASH_0731 = 'deepseek-v4-flash-0731'
    DEEPSEEK_V_4_PRO_0813 = 'deepseek-v4-pro-0813'

    GEMINI_3_FLASH_PREVIEW = 'gemini-3-flash-preview'
    GEMINI_3_1_PRO_PREVIEW = 'gemini-3.1-pro-preview'
    GEMINI_3_1_FLASH_LITE = 'gemini-3.1-flash-lite'
    GEMINI_3_5_FLASH = 'gemini-3.5-flash'
    GEMINI_3_6_FLASH = 'gemini-3.6-flash'
    GEMINI_3_7_FLASH = 'gemini-3.7-flash'

    GLM_5 = 'glm-5'
    GLM_5_3 = 'glm-5.3'

    GPT_5_1 = 'gpt-5.1'
    GPT_5_2 = 'gpt-5.2'
    GPT_6_3_ASTRA = 'gpt-6.3-astra'
    GPT_6_2_SOL = 'gpt-6.2-sol'
    GPT_6_1_TERRA = 'gpt-6.1-terra'
    GPT_6_LUNA = 'gpt-6-luna'
    GPT_OSS_120B = 'gpt-oss-120b'
    GPT_OSS_20B = 'gpt-oss-20b'

    GROK_4_6 = 'grok-4.6'

    KIMI_K2_0905 = 'kimi-k2-instruct-0905'
    KIMI_K3 = 'kimi-k3'
    KIMI_K_2_5 = 'kimi-k2.5'

    LLAMA_3_3_70B_VERSATILE = 'llama-3.3-70b-versatile'

    MIMO_V_2_5 = 'mimo-v2.5'

    MINIMAX_M_2_5 = 'minimax-m2.5'
    MINIMAX_M_2_7 = 'minimax-m2.7'
    MINIMAX_M_3 = 'minimax-m3'

    NEMOTRON_3_SUPER = 'nemotron-3-super'

    QWEN_3_5 = 'qwen-3.5'
    QWEN_3_7_FLASH = 'qwen3.7-flash'
    QWEN_3_8_27B = 'qwen3.8-27b'
    QWEN_3_8_2_4T_A95B = 'qwen3.8-2.4t-a95b'
    QWEN_3_8_MAX = 'qwen3.8-max'


class TavilySearchCategory(Enum):
    # https://docs.tavily.com/documentation/api-reference/endpoint/search
    GENERAL = 'general'
    FINANCE = 'finance'
    NEWS = 'news'

class TavilySearchDepth(Enum):
    # https://docs.tavily.com/documentation/api-reference/endpoint/search
    ADVANCED = 'advanced'
    BASIC = 'basic'

class NodeBase(BaseModel):
    model_config = ConfigDict(frozen=True)

    # Class attributes
    QUERY_WRITER: ClassVar[str] = 'query_writer'
    WEB_SEARCH: ClassVar[str] = 'web_search'
