from comfy_api.latest import ComfyExtension
from server import PromptServer

from . import routes
from .nodes import SERVERS_FILE, EALLMChat, EALLMUnload

WEB_DIRECTORY = "./web"
__all__ = ["comfy_entrypoint", "WEB_DIRECTORY"]

routes.register(PromptServer.instance.routes, SERVERS_FILE)


class EALLMExtension(ComfyExtension):
    async def get_node_list(self):
        return [EALLMChat, EALLMUnload]


async def comfy_entrypoint():
    return EALLMExtension()
