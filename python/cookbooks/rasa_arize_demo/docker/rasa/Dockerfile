FROM rasa/rasa-pro:3.21.2

# LiteLLM's OpenTelemetry callback (already in the image) emits the GenAI spans, so the
# only addition is the bootstrap that loads at interpreter start.
COPY genai_bootstrap/ /opt/genai_bootstrap/
