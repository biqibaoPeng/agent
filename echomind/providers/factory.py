"""Construct the configured provider and register shutdown ownership."""

from anthropic import AsyncAnthropic

from echomind.providers.openai_responses import OpenAIResponsesClient


def open_provider(settings, client, stack):
    """Own only clients created here. Demo always ignores injected providers."""
    demo = settings.mode == "demo"
    if demo:
        client = None
    elif client is None:
        if settings.provider == "openai":
            client = OpenAIResponsesClient(api_key=settings.api_key, base_url=settings.base_url)
        else:
            client = AsyncAnthropic(
                api_key=settings.api_key,
                base_url=settings.base_url,
                timeout=10,
                max_retries=0,
            )
        stack.push_async_callback(client.close)
    return client
