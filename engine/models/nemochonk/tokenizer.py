"""Mistral v15 (`tekken.json`) tokenizer adapter for TandemEngine.

Wraps `mistral_common`'s `MistralTokenizer` behind the HuggingFace-compatible interface expected by TandemEngine's
server, `Detokenizer`, `Reasoning`, and `bracket_args` tool-call parser:
  - Preserves `[TOOL_CALLS]`, `[CALL_ID]`, `[ARGS]` tokens intact when `skip_special_tokens=True` while stripping
    turn/control/media tokens (`<s>`, `</s>`, `[INST]`, `[/INST]`, `[IMG]`, etc.).
  - Bridges `[THINK]` (id 34) <-> `<think>` and `[/THINK]` (id 35) <-> `</think>` at the decode/encode boundary so
    `server/stream.py`'s `Reasoning` splitter and `ThinkBudget` forced close work natively.
  - Supports `reasoning_effort` (`low`/`high`/`max`, or `none` when `enable_thinking=False`), native tool schemas,
    multi-turn tool call / tool result messages, and Pixtral image chunks (`[IMG]`, `[IMG_BREAK]`, `[IMG_END]`).
"""

from __future__ import annotations

import json
import os
import re

from engine.settings import SETTINGS as _S
from server.stream import CLOSE_THINK, OPEN_THINK

_THINK_OPEN_RAW = "[THINK]"
_THINK_CLOSE_RAW = "[/THINK]"
_KEEP_TOOL_TAGS = ("[TOOL_CALLS]", "[CALL_ID]", "[ARGS]")
_VALID_EFFORTS = ("low", "high", "max")


class _Encoding(dict):
    """Minimal HuggingFace `BatchEncoding`-compatible dict supporting attribute access and `.to(device)`."""

    def __getattr__(self, name: str):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def to(self, device):
        out = _Encoding()
        for k, v in self.items():
            out[k] = v.to(device) if hasattr(v, "to") else v
        return out


class _TokenOnlyImageEncoder:
    """Fallback wrapper when mistral_common's ImageEncoder cannot import cv2.

    `NemoChonkTokenizer.apply_chat_template` only passes a 28x28 dummy image to obtain the
    exact `[IMG, IMG_END]` placeholder tokens and discards the resized pixel array.
    """

    def __init__(self, inner):
        self._inner = inner
        self.image_config = inner.image_config
        self.special_ids = inner.special_ids

    @property
    def image_token(self) -> int:
        return self._inner.image_token

    @property
    def mm_config(self):
        return self._inner.image_config

    def __call__(self, content):
        import numpy as np
        from mistral_common.tokens.tokenizers.image import ImageEncoding, image_from_chunk

        img = image_from_chunk(content)
        w, h = self._inner._image_to_num_tokens(img)
        tokens = ([self.special_ids.img] * w + [self.special_ids.img_break]) * h
        tokens[-1] = self.special_ids.img_end
        side_h = h * self.image_config.image_patch_size * self.image_config.spatial_merge_size
        side_w = w * self.image_config.image_patch_size * self.image_config.spatial_merge_size
        return ImageEncoding(tokens=tokens, image=np.zeros((3, side_h, side_w), dtype=np.float32))


def _guard_image_encoder(mtok) -> None:
    """Ensure `mtok.instruct_tokenizer.image_encoder` works even if OpenCV (cv2) is missing."""
    inst = getattr(mtok, "instruct_tokenizer", None)
    enc = getattr(inst, "image_encoder", None)
    if enc is None:
        return
    try:
        from PIL import Image as PILImage
        from mistral_common.protocol.instruct.chunk import ImageChunk

        side = int(enc.image_config.image_patch_size) * int(enc.image_config.spatial_merge_size)
        enc(ImageChunk(image=PILImage.new("RGB", (max(1, side), max(1, side)), (0, 0, 0))))
    except (ImportError, NameError, OSError):
        inst.image_encoder = _TokenOnlyImageEncoder(enc)


class NemoChonkTokenizer:
    """HuggingFace-compatible wrapper over Mistral v15 `tekken.json` via `mistral_common`."""

    def __init__(self, path: str):
        try:
            from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "mistral-common is required for NemoChonk models (tekken.json tokenizer). "
                "Update the engine environment with `bash install.sh --update` (or install "
                "`mistral-common==1.13.1` and `opencv-python-headless==5.1.0.95` into the engine venv)."
            ) from exc

        tekken_path = os.path.join(path, "tekken.json") if os.path.isdir(path) else path
        if not os.path.isfile(tekken_path):
            raise FileNotFoundError(f"tekken.json not found at {tekken_path}")
        self._mtok = MistralTokenizer.from_file(tekken_path)
        _guard_image_encoder(self._mtok)
        self._tek = self._mtok.instruct_tokenizer.tokenizer
        self.vocab_size = int(self._tek.n_words)
        self.bos_token_id = int(self._tek.bos_id)
        self.eos_token_id = int(self._tek.eos_id)
        self.pad_token_id = int(getattr(self._tek, "pad_id", self.eos_token_id))
        self.unk_token_id = getattr(self._tek, "unk_id", None)
        self.bos_token = "<s>"
        self.eos_token = "</s>"

        # Special token id map (tekken stores dicts `{"rank": id, "token_str": str, ...}`)
        self._special_str_to_id: dict[str, int] = {}
        self._special_id_to_str: dict[int, str] = {}
        for idx, tok in enumerate(getattr(self._tek, "_all_special_tokens", ())):
            if isinstance(tok, dict):
                s = str(tok.get("token_str", ""))
                tid = int(tok.get("rank", idx))
            elif isinstance(tok, str):
                s = tok
                tid = idx
            else:
                s = str(getattr(tok, "token_str", tok))
                tid = int(getattr(tok, "rank", idx))
            if s:
                self._special_str_to_id[s] = tid
                self._special_id_to_str[tid] = s

        self.think_open_id = self._special_str_to_id.get(_THINK_OPEN_RAW, 34)
        self.think_close_id = self._special_str_to_id.get(_THINK_CLOSE_RAW, 35)
        self.inst_open_id = self._special_str_to_id.get("[INST]")
        self.inst_close_id = self._special_str_to_id.get("[/INST]")
        self.tool_calls_id = self._special_str_to_id.get("[TOOL_CALLS]", 9)
        self.call_id_tok = self._special_str_to_id.get("[CALL_ID]", 33)
        self.args_id = self._special_str_to_id.get("[ARGS]", 32)
        self.image_token_id = self._special_str_to_id.get("[IMG]", 10)
        self.image_break_id = self._special_str_to_id.get("[IMG_BREAK]", 12)
        self.image_end_id = self._special_str_to_id.get("[IMG_END]", 13)

        self.all_special_ids = list(self._special_id_to_str.keys())
        self.all_special_tokens = list(self._special_id_to_str.values())
        self._preserved_ids = {
            self.think_open_id: OPEN_THINK,
            self.think_close_id: CLOSE_THINK,
            self.tool_calls_id: "[TOOL_CALLS]",
            self.call_id_tok: "[CALL_ID]",
            self.args_id: "[ARGS]",
        }
        self._tag_lookup = {
            s: idx
            for s, idx in self._special_str_to_id.items()
            if s and not s.startswith("<SPECIAL_")
        }
        self._tag_lookup[OPEN_THINK] = self.think_open_id
        self._tag_lookup[CLOSE_THINK] = self.think_close_id
        self._split_re = re.compile(
            "(" + "|".join(re.escape(k) for k in sorted(self._tag_lookup.keys(), key=len, reverse=True)) + ")"
        )

    def __len__(self) -> int:
        return self.vocab_size

    def grammar_byte_pieces(self) -> list[bytes | None]:
        """Exact raw byte sequence per token id for grammar masks, bypassing GPT-2 byte-unicode decoding.

        Special tokens (`self._special_id_to_str`) return `None` so `[THINK]`, `[/THINK]`, `[IMG]`,
        BOS/EOS, and reserved control ids stay masked unless explicitly authorized via `grammar_markers()`.
        """
        special = self._special_id_to_str
        id_to_bytes = getattr(self._tek, "id_to_byte_piece", None)
        out: list[bytes | None] = [None] * self.vocab_size
        if callable(id_to_bytes):
            for i in range(self.vocab_size):
                if i in special:
                    continue
                b = id_to_bytes(i)
                if b:
                    out[i] = bytes(b)
            return out
        for i in range(self.vocab_size):
            if i in special:
                continue
            s = self._tek.decode([i], special_token_policy="ignore")
            if s:
                out[i] = s.encode("utf-8")
        return out

    def grammar_markers(self) -> dict[str, int]:
        """Authorized native tool-call marker token ids for constrained decoding (`bracket_args`).

        Only `[TOOL_CALLS]` and `[ARGS]` are exposed; reasoning, image, BOS/EOS, and reserved
        special tokens are never authorized here.
        """
        return {
            "[TOOL_CALLS]": self.tool_calls_id,
            "[ARGS]": self.args_id,
        }

    def template_marks(self) -> tuple[int, list[int], int] | None:
        """User-turn marks `([INST], [], [/INST])` for server `_marks_of` and `EndAlign`."""
        if self.inst_open_id is None or self.inst_close_id is None:
            return None
        if self.inst_open_id == self.inst_close_id:
            return None
        return (int(self.inst_open_id), [], int(self.inst_close_id))

    def assistant_end_id(self) -> int:
        """Assistant turn terminator token id (`</s>`), distinct from user-turn closer `[/INST]`."""
        return int(self.eos_token_id)

    def convert_tokens_to_ids(self, tokens):
        if isinstance(tokens, str):
            if tokens in self._tag_lookup:
                return self._tag_lookup[tokens]
            if tokens in self._special_str_to_id:
                return self._special_str_to_id[tokens]
            ids = self._tek.encode(tokens, bos=False, eos=False)
            return ids[0] if len(ids) == 1 else self.unk_token_id
        return [self.convert_tokens_to_ids(t) for t in tokens]

    def convert_ids_to_tokens(self, ids):
        if isinstance(ids, int):
            if ids in self._preserved_ids:
                return self._preserved_ids[ids]
            if ids in self._special_id_to_str:
                return self._special_id_to_str[ids]
            return self._tek.decode([ids], special_token_policy="keep")
        return [self.convert_ids_to_tokens(int(i)) for i in ids]

    def encode(self, text: str, add_special_tokens: bool = True, **kw) -> list[int]:
        if not text:
            return [self.bos_token_id] if add_special_tokens else []
        out: list[int] = [self.bos_token_id] if add_special_tokens else []
        for part in self._split_re.split(text):
            if not part:
                continue
            tid = self._tag_lookup.get(part)
            if tid is not None:
                out.append(tid)
            else:
                out.extend(int(i) for i in self._tek.encode(part, bos=False, eos=False))
        return out

    def __call__(self, text, add_special_tokens: bool = True, return_tensors: str | None = None, **kw):
        if isinstance(text, str):
            ids = self.encode(text, add_special_tokens=add_special_tokens)
            if return_tensors == "pt":
                import torch
                return _Encoding(input_ids=torch.tensor([ids], dtype=torch.long))
            return _Encoding(input_ids=ids)
        seqs = [self.encode(t, add_special_tokens=add_special_tokens) for t in text]
        return _Encoding(input_ids=seqs)

    def decode(self, ids, skip_special_tokens: bool = True, **kw) -> str:
        id_list = [int(x) for x in (ids.tolist() if hasattr(ids, "tolist") else ids)]
        if not id_list:
            return ""
        if not skip_special_tokens:
            txt = self._tek.decode(id_list, special_token_policy="keep")
            return txt.replace(_THINK_OPEN_RAW, OPEN_THINK).replace(_THINK_CLOSE_RAW, CLOSE_THINK)
        # Keep structural tags (`<think>`, `</think>`, `[TOOL_CALLS]`, `[CALL_ID]`, `[ARGS]`),
        # drop all other special tokens cleanly while preserving byte-level UTF-8 decoding across runs.
        pieces: list[str] = []
        run: list[int] = []
        special_set = self._special_id_to_str
        preserved = self._preserved_ids
        for tid in id_list:
            if tid in preserved:
                if run:
                    pieces.append(self._tek.decode(run, special_token_policy="ignore"))
                    run.clear()
                pieces.append(preserved[tid])
            elif tid in special_set:
                if run:
                    pieces.append(self._tek.decode(run, special_token_policy="ignore"))
                    run.clear()
            else:
                run.append(tid)
        if run:
            pieces.append(self._tek.decode(run, special_token_policy="ignore"))
        return "".join(pieces)

    def batch_decode(self, seqs, skip_special_tokens: bool = True, **kw) -> list[str]:
        return [self.decode(s, skip_special_tokens=skip_special_tokens) for s in seqs]

    def _convert_content(self, content):
        """Convert OpenAI string or multimodal part list into `mistral_common` text/chunk list.

        Each image part becomes a minimal 28x28 dummy `ImageChunk` (which `mistral_common` encodes as exact
        `[IMG, IMG_END]` with zero whitespace/BPE bleed across adjacent text), later collapsed to one `[IMG]`
        placeholder for `NemoChonkVisionTower.context(...)` to expand to the real image grid.
        """
        if not isinstance(content, list):
            return content if content is not None else ""
        from mistral_common.protocol.instruct.chunk import ImageChunk, TextChunk
        from PIL import Image as PILImage

        chunks = []
        dummy_img = None
        for part in content:
            if isinstance(part, str):
                if part:
                    chunks.append(TextChunk(text=part))
                continue
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype in ("image_url", "image", "input_image") or "image_url" in part or "image" in part:
                if dummy_img is None:
                    dummy_img = PILImage.new("RGB", (28, 28), (0, 0, 0))
                chunks.append(ImageChunk(image=dummy_img))
            elif ptype == "text" or "text" in part:
                txt = str(part.get("text") or "")
                if txt:
                    chunks.append(TextChunk(text=txt))
        return chunks if chunks else ""

    def _sanitize_fn_name(self, raw: object, *, allow_none: bool = False) -> str | None:
        if raw is None:
            return None if allow_none else "tool"
        s = str(raw).strip()
        if not s:
            return None if allow_none else "tool"
        if re.match(r"^[a-zA-Z0-9_-]{1,64}$", s):
            return s
        cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", s)[:64]
        return cleaned if cleaned else (None if allow_none else "tool")

    def _to_mistral_request(self, messages: list[dict], tools=None, reasoning_effort: str | None = "high"):
        from mistral_common.protocol.instruct.chunk import TextChunk, ThinkChunk
        from mistral_common.protocol.instruct.messages import (
            AssistantMessage,
            SystemMessage,
            ToolMessage,
            UserMessage,
        )
        from mistral_common.protocol.instruct.request import ChatCompletionRequest
        from mistral_common.protocol.instruct.tool_calls import Function, FunctionCall, Tool, ToolCall

        m_msgs = []
        has_images = False
        call_id_to_name: dict[str, str] = {}

        for msg in messages:
            role = str(msg.get("role", "user"))
            content = msg.get("content")
            prev_role = m_msgs[-1].role if m_msgs else None

            if role in ("system", "developer"):
                txt = content if isinstance(content, str) else (
                    "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("text"))
                    if isinstance(content, list)
                    else str(content or "")
                )
                # Mistral v15 validator rejects `assistant -> system` and `tool -> system`;
                # keep mid-conversation injected reminders as UserMessage so ordering stays valid.
                if prev_role in ("assistant", "tool"):
                    m_msgs.append(UserMessage(content=txt))
                else:
                    m_msgs.append(SystemMessage(content=txt))
            elif role == "user":
                conv = self._convert_content(content)
                if isinstance(conv, list):
                    has_images = has_images or any(type(c).__name__ == "ImageChunk" for c in conv)
                m_msgs.append(UserMessage(content=conv))
            elif role == "assistant":
                tcs = None
                raw_tcs = msg.get("tool_calls")
                if raw_tcs:
                    tcs = []
                    for j, tc in enumerate(raw_tcs):
                        fn = tc.get("function") or {}
                        args = fn.get("arguments", "{}")
                        if not isinstance(args, str):
                            args = json.dumps(args, ensure_ascii=False)
                        raw_id = str(tc.get("id") or "").strip()
                        if not raw_id or raw_id == "null":
                            raw_id = f"call_{j:09d}"
                        fn_name = self._sanitize_fn_name(fn.get("name"), allow_none=False)
                        call_id_to_name[raw_id] = fn_name
                        tcs.append(ToolCall(
                            id=raw_id,
                            function=FunctionCall(name=fn_name, arguments=args),
                        ))
                if isinstance(content, str):
                    txt = content
                elif isinstance(content, list):
                    txt = "".join(
                        str(p.get("text", "")) if isinstance(p, dict) else str(p)
                        for p in content
                    )
                else:
                    txt = ""
                rc = msg.get("reasoning_content")
                if isinstance(rc, str) and rc:
                    chunks = [ThinkChunk(thinking=rc)]
                    if txt:
                        chunks.append(TextChunk(text=txt))
                    a_content = chunks
                else:
                    a_content = txt if (txt or not tcs) else None
                m_msgs.append(AssistantMessage(content=a_content, tool_calls=tcs))
            elif role == "tool":
                raw_id = str(msg.get("tool_call_id") or "").strip()
                if not raw_id or raw_id == "null":
                    raw_id = "call_000000000"
                # OpenAI `role: "tool"` messages often omit `name`; never pass empty `""`
                # because mistral_common rejects `name=""` with InvalidToolMessageException.
                raw_name = msg.get("name")
                if not raw_name:
                    raw_name = call_id_to_name.get(raw_id)
                safe_name = self._sanitize_fn_name(raw_name, allow_none=True)
                if isinstance(content, list):
                    t_content = self._convert_content(content)
                    if isinstance(t_content, list):
                        has_images = has_images or any(type(c).__name__ == "ImageChunk" for c in t_content)
                elif isinstance(content, str):
                    t_content = content
                elif content is None:
                    t_content = ""
                else:
                    t_content = json.dumps(content, ensure_ascii=False)
                m_msgs.append(ToolMessage(
                    tool_call_id=raw_id,
                    name=safe_name,
                    content=t_content,
                ))

        # Mistral serving validator requires final message to be user/tool (or assistant with prefix=True).
        trailing_assistant = bool(m_msgs and isinstance(m_msgs[-1], AssistantMessage))
        if len(m_msgs) > 1 and isinstance(m_msgs[-1], SystemMessage):
            m_msgs[-1] = UserMessage(content=m_msgs[-1].content)
        elif trailing_assistant and not m_msgs[-1].prefix:
            m_msgs[-1] = AssistantMessage(
                content=m_msgs[-1].content if (m_msgs[-1].content or m_msgs[-1].tool_calls) else "",
                tool_calls=m_msgs[-1].tool_calls,
                prefix=True,
            )

        m_tools = None
        if tools:
            from mistral_common.protocol.instruct.validator import validate_json_schema_by_draft7

            m_tools = []
            for t in tools:
                fn = t.get("function") if isinstance(t, dict) else None
                if isinstance(fn, dict):
                    params = dict(fn.get("parameters") or {"type": "object", "properties": {}})
                    try:
                        validate_json_schema_by_draft7(value=params)
                    except Exception:
                        params = {"type": "object", "properties": {}}
                    m_tools.append(Tool(function=Function(
                        name=self._sanitize_fn_name(fn.get("name"), allow_none=False),
                        description=str(fn.get("description") or ""),
                        parameters=params,
                    )))

        eff = reasoning_effort if reasoning_effort in _VALID_EFFORTS else None
        return ChatCompletionRequest(messages=m_msgs, tools=m_tools, reasoning_effort=eff), has_images, trailing_assistant

    def apply_chat_template(
        self,
        messages,
        tools=None,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        continue_final_message: bool = False,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        **kw,
    ):
        if add_generation_prompt and continue_final_message:
            raise ValueError("add_generation_prompt and continue_final_message cannot both be true")
        if enable_thinking is False or reasoning_effort in ("off", "none"):
            eff = None
        else:
            eff = reasoning_effort if reasoning_effort in _VALID_EFFORTS else "high"
        req, has_images, trailing_assistant = self._to_mistral_request(
            messages, tools=tools, reasoning_effort=eff
        )
        enc = self._mtok.encode_chat_completion(req)
        raw_toks = [int(x) for x in enc.tokens]
        if has_images:
            # Collapse each dummy 28x28 `[IMG, IMG_END]` pair into one `[IMG]` placeholder for `vision.expand()`
            toks = []
            i = 0
            n = len(raw_toks)
            while i < n:
                if raw_toks[i] == self.image_token_id and i + 1 < n and raw_toks[i + 1] == self.image_end_id:
                    toks.append(self.image_token_id)
                    i += 2
                else:
                    toks.append(raw_toks[i])
                    i += 1
        else:
            toks = raw_toks
        # Closed trailing assistant turn (continue_final_message=False): mistral_common required prefix=True
        # for validation, so append EOS to close the turn cleanly.
        if trailing_assistant and not continue_final_message:
            toks = toks + [self.eos_token_id]
        # When thinking is explicitly disabled and a generation prompt is active, close an empty think block
        # (never for prefix continuations or add_generation_prompt=False; RND-64 opt-in NEMOCHONK_OFF_THINK_PAIR=0
        # omits synthetic `[THINK][/THINK]` for paired thinking-off transformation diagnostics).
        is_prefix = bool(trailing_assistant and continue_final_message)
        off_think_pair = (_S.get("NEMOCHONK_OFF_THINK_PAIR") or "1").strip() != "0"
        if (
            add_generation_prompt
            and not is_prefix
            and off_think_pair
            and (enable_thinking is False or reasoning_effort in ("off", "none"))
        ):
            toks = toks + [self.think_open_id, self.think_close_id]
        ret_t = kw.get("return_tensors")
        if ret_t == "pt":
            import torch

            return _Encoding(input_ids=torch.tensor([toks], dtype=torch.long))
        if tokenize or kw.get("return_dict"):
            return _Encoding(input_ids=toks) if kw.get("return_dict") else toks
        # Return exact decoded text when caller explicitly asks for `tokenize=False`
        return self._tek.decode(toks, special_token_policy="keep")


def load_tokenizer(path: str) -> NemoChonkTokenizer:
    return NemoChonkTokenizer(path)
