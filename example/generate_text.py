
"""Run inference using a pretrained language model."""

import logging

from transformers import pipeline, set_seed


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)

MODEL_NAME = "distilbert/distilgpt2"

PROMPT = (
    "In software engineering, "
    "a large language model is"
)

MAX_NEW_TOKENS = 50


def main() -> None:
    logging.info("Loading model: %s", MODEL_NAME)

    try:
        generator = pipeline(
            task="text-generation",
            model=MODEL_NAME,
            device=-1,  # CPU
        )

        set_seed(42)

        # Inspect the tokenizer.
        tokens = generator.tokenizer.tokenize(PROMPT)

        token_ids = generator.tokenizer.encode(
            PROMPT,
            add_special_tokens=False,
        )

        print("\nOriginal prompt:")
        print(PROMPT)

        print("\nTokens:")
        print(tokens)

        print("\nToken IDs:")
        print(token_ids)

        print("\nInput token count:")
        print(len(token_ids))

        # Run inference.
        outputs = generator(
            PROMPT,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=0.8,
            top_p=0.9,
            pad_token_id=generator.tokenizer.eos_token_id,
            return_full_text=False,
        )

        print("\nGenerated response:")
        print(outputs[0]["generated_text"])

    except OSError as exc:
        logging.exception(
            "Unable to load model or tokenizer: %s",
            exc,
        )
        raise

    except Exception:
        logging.exception("Text generation failed.")
        raise


if __name__ == "__main__":
    main()
