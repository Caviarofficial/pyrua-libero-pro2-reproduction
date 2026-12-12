"""Check whether upstream MCP preserves image blocks before the Codex client."""
import asyncio
import io
import json
import os
import subprocess
import sys
from PIL import Image, ImageDraw, ImageFont
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from pyrualean.arms import ArmResult
from pyrualean.mcp_server import ArmMcpServer

class Toolkit:
    def get_tools_spec(self):
        return [{"name": "probe", "description": "Return a synthetic camera image.",
                 "input_schema": {"type": "object", "properties": {}}}]

    def execute_tool(self, name, arguments):
        image = io.BytesIO()
        canvas = Image.new("RGB", (600, 160), "white")
        ImageDraw.Draw(canvas).text((25, 35), "VX7319", fill="black", font=ImageFont.load_default(size=70))
        canvas.save(image, format="PNG")
        return ArmResult({"probe": True, "images": ["synthetic.png"]}, [image.getvalue()])

async def main(url):
    async with streamablehttp_client(url) as (read, write, _):
        async with ClientSession(read, write) as client:
            await client.initialize()
            result = await client.call_tool("probe", {})
            print(json.dumps({"content_types": [block.type for block in result.content],
                              "text_prefix": result.content[0].text[:100],
                              "is_error": result.isError}))

server = ArmMcpServer(Toolkit(), annotations={"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False})
try:
    url = server.start()
    if "--codex" in sys.argv:
        environment = dict(os.environ, CODEX_HOME="/tmp/pyrua-execution-codex-home")
        completed = subprocess.run([
            "/usr/lib/chatgpt/resources/codex", "exec", "--skip-git-repo-check", "--json",
            "-m", "gpt-6-astra", "-c", f'mcp_servers.camera_probe.url="{url}"',
            "-c", 'model_catalog_json="/tmp/pyrua-plan-pdMYpe/upstream/src/pyrualean/codex-catalog-gpt-6-astra-fallback.json"',
            "Call camera_probe.probe once, then report only the text printed in its returned image. Use no other tools."
        ], env=environment, capture_output=True, text=True)
        print(completed.stdout)
        print(completed.stderr, file=sys.stderr)
    else:
        asyncio.run(main(url))
finally:
    server.stop()
