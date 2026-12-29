"""The Nemotron-H dialect (Nemotron 3 and Cascade): the model's Jinja chat template, `<|im_start|>` turns closed by
`<|im_end|>`, thinking in a `<think>` block, and the `<tool_call><function=...>` calls the Qwen family writes."""
from __future__ import annotations

from serve.models.qwen import Qwen
from serve.util.text import IM_END


class NemotronH(Qwen):
    name = "nemotron_h"
    stop_texts = (IM_END,)
    effort_turn = ""                    # the template has no effort turn
    video_pad = ""
    video_marker = ""
    # chat_template.jinja: tools and several calls per turn, a leading system turn, and `truncate_history_thinking`
    # (the inverse of keeping earlier turns' thinking); no effort levels beyond thinking on or off
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": False,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def template_kwargs(self, kwargs: dict) -> dict:
        if "preserve_reasoning" not in kwargs:
            return kwargs
        out = dict(kwargs)
        out["truncate_history_thinking"] = not out.pop("preserve_reasoning")
        return out
