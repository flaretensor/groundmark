from dataclasses import dataclass

MODEL = "nvidia/Nemotron-3.5-Super-VL"
# The answer judge was compared with gpt-oss-120b and three other candidates on the same 600
# human-labeled EVOUNA pairs with the simpleqa_verified rubric (2026-12-04). MiniMax agreed with
# the human labels most often (94.3% vs 90.7-92.8%) and cost least per call; paired differences
# against gpt-oss-120b and GLM were within noise, while Gemma and Qwen were significantly worse.
JUDGE_MODEL = "MiniMaxAI/MiniMax-M3.1-Flash"
# The original judge. Its EVOUNA run and earlier evaluation grades stay valid as recorded.
LEGACY_JUDGE_MODEL = "openai/gpt-oss-120b"
EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-8B"
CATALOG_RETRIEVED = "2026-11-20"
CATALOG_URL = "https://tokenfactory.nebius.com/api/public/models_info"
NANOS_PER_DOLLAR = 1_000_000_000


@dataclass(frozen=True)
class Price:
    # Nanodollars per token, so reservations and settlements use exact integers.
    input: int
    cached: int
    output: int

    def cost(self, input_tokens: int, output_tokens: int, cached_tokens: int = 0) -> int:
        cached_tokens = min(input_tokens, cached_tokens)
        return (
            (input_tokens - cached_tokens) * self.input
            + cached_tokens * self.cached
            + output_tokens * self.output
        )


# Answer-judge candidates for validation against human labels: every catalog text model priced
# at or below LEGACY_JUDGE_MODEL for both input and output, excluding the Nemotron family that
# writes the answers. Prices are the Nebius catalog values on 2026-12-04.
JUDGE_CANDIDATES = (
    "google/gemma-3-27b-it",
    "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "zai-org/GLM-5.3-Flash",
    "MiniMaxAI/MiniMax-M3.1-Flash",
)
JUDGE_MODELS = (LEGACY_JUDGE_MODEL, *JUDGE_CANDIDATES)
COMPLETION_MODELS = (MODEL, *JUDGE_MODELS)

PRICES = {
    MODEL: Price(input=300, cached=60, output=900),
    LEGACY_JUDGE_MODEL: Price(input=150, cached=150, output=600),
    "google/gemma-3-27b-it": Price(input=100, cached=40, output=300),
    "Qwen/Qwen3-30B-A3B-Instruct-2507": Price(input=100, cached=100, output=300),
    "zai-org/GLM-5.3-Flash": Price(input=150, cached=30, output=500),
    "MiniMaxAI/MiniMax-M3.1-Flash": Price(input=150, cached=15, output=600),
    EMBEDDING_MODEL: Price(input=10, cached=10, output=0),
}
