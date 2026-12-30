import asyncio
import json
import os
from contextlib import AsyncExitStack
from datetime import date
from typing import Any

import httpx

from client import MCPClient
from dotenv import load_dotenv
from openai import APIConnectionError, InternalServerError, OpenAI, RateLimitError

load_dotenv()

# Gemini supports the OpenAI API format, so the OpenAI library works with it.
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
# Tried in order: if one model is overloaded, the next one is used.
MODELS = ["gemini-flash-lite-latest", "gemini-flash-latest"]
MAX_STEPS = 12

SYSTEM_PROMPT = """You are a weather assistant. Today is {today}.
Answer in the language of the question, briefly and clearly.
Use the tools to get weather data, and never invent data.
For a city in Israel, complete all the tool steps in order, one at a time,
and read the forecast content before you answer."""


class ChatHost:
    def __init__(self):
        self.mcp_clients: list[MCPClient] = [
            MCPClient("./weather_USA.py"),
            MCPClient("./weather_Israel.py"),
        ]
        self.tool_clients: dict[str, tuple[MCPClient, str]] = {}
        self.clients_connected = False
        self.exit_stack = AsyncExitStack()
        # For Netfree
        transport = httpx.HTTPTransport(verify=False)
        self.llm = OpenAI(
            api_key=os.environ["GEMINI_API_KEY"],
            base_url=GEMINI_BASE_URL,
            http_client=httpx.Client(transport=transport),
            timeout=40,
            max_retries=0,
        )

    async def connect_mcp_clients(self):
        """Connect all configured MCP clients once."""
        if self.clients_connected:
            return

        for client in self.mcp_clients:
            if client.session is None:
                await client.connect_to_server()

        if not self.mcp_clients:
            raise RuntimeError("No MCP clients are connected")

        self.clients_connected = True

    async def get_available_tools(self) -> list[dict[str, Any]]:
        """Collect tools from all MCP clients and map them back to their owner."""
        await self.connect_mcp_clients()
        self.tool_clients = {}
        available_tools: list[dict[str, Any]] = []

        for client in self.mcp_clients:
            if client.session is None:
                print(f"Warning: MCP client {client.client_name} is not connected, skipping")
                continue

            try:
                response = await client.session.list_tools()
                for tool in response.tools:
                    exposed_name = f"{client.client_name}__{tool.name}"
                    if exposed_name in self.tool_clients:
                        raise RuntimeError(f"Duplicate tool name detected: {exposed_name}")

                    self.tool_clients[exposed_name] = (client, tool.name)
                    available_tools.append(
                        {
                            "type": "function",
                            "function": {
                                "name": exposed_name,
                                "description": f"[{client.client_name}] {tool.description}",
                                "parameters": tool.inputSchema,
                            },
                        }
                    )
            except Exception as e:
                print(f"Warning: Failed to get tools from {client.client_name}: {str(e)}")
                continue

        if not available_tools:
            raise RuntimeError("No tools available from any MCP client")

        return available_tools


    async def call_llm(self, messages: list[Any], tools: list[dict[str, Any]]):
        """Call the first model that is available."""
        last_error = None
        for model in MODELS:
            try:
                # Run in a thread so the web server is not blocked while waiting.
                return await asyncio.to_thread(
                    self.llm.chat.completions.create,
                    model=model,
                    max_tokens=4000,
                    messages=messages,
                    tools=tools,
                )
            except (InternalServerError, RateLimitError, APIConnectionError) as e:
                print(f"Warning: {model} is not available: {type(e).__name__}")
                last_error = e
        raise last_error

    async def ask(self, history: list[dict[str, str]]) -> tuple[str, list[str]]:
        """Answer the last message in the conversation.

        Returns the answer and the names of the tools that were called.
        """
        system = SYSTEM_PROMPT.format(today=date.today().strftime("%A %d/%m/%Y"))
        messages: list[Any] = [{"role": "system", "content": system}, *history]
        available_tools = await self.get_available_tools()
        called_tools = []

        for _ in range(MAX_STEPS):
            response = await self.call_llm(messages, available_tools)
            message = response.choices[0].message
            messages.append(message)

            if not message.tool_calls:
                return message.content or "", called_tools

            for tool_call in message.tool_calls:
                tool_name = tool_call.function.name
                tool_args = json.loads(tool_call.function.arguments or "{}")

                if tool_name not in self.tool_clients:
                    raise RuntimeError(f"Unknown tool requested by model: {tool_name}")

                client, original_tool_name = self.tool_clients[tool_name]
                if client.session is None:
                    raise RuntimeError(f"MCP client {client.client_name} is not connected")

                print(f"[Calling tool {tool_name} with args {tool_args}]")
                result = await client.session.call_tool(original_tool_name, tool_args)
                called_tools.append(original_tool_name)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": "\n".join(
                            block.text for block in result.content if block.type == "text"
                        ),
                    }
                )

        raise RuntimeError("Too many tool calls without a final answer")

    async def process_query(self, query: str) -> str:
        """Answer a single question (used by the terminal chat)."""
        answer, _ = await self.ask([{"role": "user", "content": query}])
        return answer

    async def chat_loop(self):
        """Run an interactive chat loop"""
        print("\nMCP Client Started!")
        print("Type your queries or 'quit' to exit.")
        
        while True:
            try:
                query = input("\nQuery: ").strip()
                
                if query.lower() == 'quit':
                    break
                
                response = await self.process_query(query)
                print("\n" + response)
                
            except Exception as e:
                print(f"\nchat_loop Error: {str(e)}")
                
    async def cleanup(self):
        """Clean up resources"""
        for client in reversed(self.mcp_clients):
            await client.cleanup()
        await self.exit_stack.aclose()
        
        
async def main():
    host = ChatHost()
    try:
        await host.chat_loop()
    finally:
        await host.cleanup()
        
if __name__ == "__main__":
    asyncio.run(main())
