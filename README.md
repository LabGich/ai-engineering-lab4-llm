## What are we building?

A Python script that:

1. Loads a pretrained language model.
2. Loads its tokenizer.
3. Converts text into token IDs.
4. Sends a prompt to the model.
5. Generates additional tokens.
6. Converts the generated tokens back into readable text.

This is inference, not training.

## Project Structure
```text
ai-engineering-lab4-llm/
│
├── .venv/
│
├── examples/
│   └── generate_text.py
│
└── requirements.txt
```
## Note

The model weights and tokenizer files will be downloaded from Hugging Face the first time you run the script. An internet connection is required for that initial download.

## Run the Application

You should see the tokenizer output, token IDs and a generated continuation.
The generated response will vary depending on generation settings and the model.
Don't expect DistilGPT2 to behave like ChatGPT. It is intentionally a small base language model.

## Understanding the Implementation

Code	                Purpose
pipeline()	            Loads the model and provides an inference interface
MODEL_NAME	            Identifies the pretrained model
tokenizer.tokenize()	Shows the text's token pieces
tokenizer.encode()	    Converts text to token IDs
max_new_tokens	        Limits the number of newly generated tokens
do_sample=True	        Enables probabilistic sampling
temperature	            Controls sampling distribution sharpness
top_p	                Restricts sampling to a cumulative probability threshold
return_full_text=False	Returns the new continuation rather than the prompt plus continuation

The Hugging Face text-generation pipeline supports pretrained autoregressive models and provides these generation controls. 
Hugging Face+1

## What did we actually achieve?

You have now used an existing LLM without:

- Creating a neural network architecture.
- Training a language model.
- Manually implementing attention.
- Managing billions of parameters.
- Building your own tokenizer.

The library handles those model-level operations.
Your application provides the input and controls the inference process.
This is the foundation of integrating LLMs into software applications.

## Engineering Considerations when using LLMs

Before building a real application, consider the following.

Concern	            Engineering approach

Model availability	Handle provider failures and timeouts
Latency	            Set appropriate timeouts and consider streaming
Cost	            Monitor input and output token usage
Context limits	    Control prompt size and retrieved context
Hallucinations	    Validate outputs and ground responses
Security	        Keep API keys on the backend
Privacy	            Apply data minimisation and provider data-handling policies
Reliability	        Evaluate model outputs against test cases
Model changes	    Version model configuration and test upgrades
Scalability	        Apply concurrency limits, queues and caching where appropriate

A very important lesson:
A model call is an external dependency, just like a payment gateway, email provider or other third-party API.
Your application must handle failures, latency, usage limits and unexpected output.
Don't build your entire application around the assumption that every LLM request will succeed.