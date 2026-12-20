"""Cascade-3 tokenizer adapter, chat template normalizer, and `nano_v3` reasoning fallback helper."""

from __future__ import annotations

import json
import os
import re

DEFAULT_IM_START_TAG = "<|im_start|>"
DEFAULT_IM_END_TAG = "<|im_end|>"
DEFAULT_EOS_TAG = "</s>"
DEFAULT_IM_END_ID = 11
DEFAULT_EOS_ID = 2
OPEN_THINK = "<think>"
CLOSE_THINK = "</think>"


def split_reasoning_fallback(
    text: str,
    *,
    enable_thinking: bool = True,
    close_tag: str = CLOSE_THINK,
    open_tag: str = OPEN_THINK,
) -> tuple[str, str | None]:
    """Split `(content, reasoning_content)` with `nano_v3` empty-final-content fallback.

    Handles two edge cases emitted by Nemotron-3 / Cascade-3 checkpoints:
      1. `enable_thinking=False`: normally returns `(text, None)`, unless the model still emitted a
         trailing `</think>` with no answer after it — in that case the stray tag is stripped and the
         text before it is preserved as `content` so the caller never receives an empty answer.
      2. A response containing `... </think>` with empty trailing content (even when thinking was
         enabled): falls back by promoting the non-empty text before `</think>` into `content` rather
         than returning an empty final response.
    """
    if not text:
        return "", None

    if close_tag in text:
        before, after = text.split(close_tag, 1)
        clean_before = before
        if clean_before.lstrip().startswith(open_tag):
            idx = clean_before.find(open_tag)
            clean_before = clean_before[idx + len(open_tag) :]
        clean_before = clean_before.strip()
        clean_after = after.lstrip("\n")

        if clean_after.strip():
            return clean_after, (clean_before or None)
        # Empty final content after `</think>` -> fallback to non-empty pre-tag text as content.
        if clean_before:
            return clean_before, None
        return "", None

    if not enable_thinking:
        return text, None
    # Unclosed reasoning with `enable_thinking=True`: keep reasoning separate.
    clean = text
    if clean.lstrip().startswith(open_tag):
        idx = clean.find(open_tag)
        clean = clean[idx + len(open_tag) :]
    return "", (clean.strip() or None)


class _LiteTokenizerBackend:
    """Minimal HF-compatible backend over `tokenizers.Tokenizer` + `jinja2` when `transformers` is absent."""

    def __init__(self, path: str):
        from jinja2 import BaseLoader, Environment
        from tokenizers import Tokenizer as HFTokenizer

        self._rt = HFTokenizer.from_file(os.path.join(path, "tokenizer.json"))
        tcfg_path = os.path.join(path, "tokenizer_config.json")
        tcfg = {}
        if os.path.isfile(tcfg_path):
            with open(tcfg_path, encoding="utf-8") as f:
                tcfg = json.load(f)

        tpl_src = None
        tpl_path = os.path.join(path, "chat_template.jinja")
        if os.path.isfile(tpl_path):
            with open(tpl_path, encoding="utf-8") as f:
                tpl_src = f.read()
        elif isinstance(tcfg.get("chat_template"), str):
            tpl_src = tcfg["chat_template"]

        if tpl_src is not None:
            tpl_src = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", tpl_src)
            env = Environment(
                loader=BaseLoader(),
                autoescape=False,
                trim_blocks=True,
                lstrip_blocks=True,
            )
            env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
            env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
            self._tpl = env.from_string(tpl_src)
        else:
            self._tpl = None

        self.bos_token = tcfg.get("bos_token") or "<s>"
        self.eos_token = tcfg.get("eos_token") or DEFAULT_EOS_TAG
        self.add_bos_token = bool(tcfg.get("add_bos_token", False))
        self.unk_token_id = None
        self.bos_token_id = self._rt.token_to_id(self.bos_token)
        self.eos_token_id = self._rt.token_to_id(self.eos_token)
        self.pad_token_id = self._rt.token_to_id(tcfg.get("pad_token") or "<pad>")

    def __len__(self) -> int:
        return int(self._rt.get_vocab_size())

    def convert_tokens_to_ids(self, tokens):
        if isinstance(tokens, str):
            return self._rt.token_to_id(tokens)
        return [self._rt.token_to_id(t) for t in tokens]

    def convert_ids_to_tokens(self, ids):
        if isinstance(ids, int):
            return self._rt.id_to_token(ids)
        return [self._rt.id_to_token(int(i)) for i in ids]

    def encode(self, text: str, add_special_tokens: bool = True, **kw) -> list[int]:
        if self._rt.post_processor is not None:
            return list(self._rt.encode(text, add_special_tokens=add_special_tokens).ids)
        ids = list(self._rt.encode(text, add_special_tokens=False).ids)
        if (
            add_special_tokens
            and self.add_bos_token
            and self.bos_token_id is not None
            and (not ids or ids[0] != self.bos_token_id)
        ):
            ids = [int(self.bos_token_id)] + ids
        return ids

    def __call__(self, text: str, add_special_tokens: bool = True, return_tensors: str | None = None, **kw):
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if return_tensors == "pt":
            import torch

            val = torch.tensor([ids], dtype=torch.long)
        else:
            val = ids

        class _Enc(dict):
            @property
            def input_ids(self):
                return self["input_ids"]

        return _Enc(input_ids=val)

    def decode(self, ids, skip_special_tokens: bool = False, **kw) -> str:
        if isinstance(ids, int):
            seq = [ids]
        elif hasattr(ids, "tolist"):
            raw = ids.tolist()
            seq = [int(raw)] if isinstance(raw, int) else [int(x) for x in raw]
        else:
            seq = [int(x) for x in ids]
        return self._rt.decode(seq, skip_special_tokens=skip_special_tokens)

    def apply_chat_template(
        self,
        messages,
        tokenize: bool = False,
        return_tensors: str | None = None,
        return_dict: bool = False,
        add_generation_prompt: bool = False,
        continue_final_message: bool | str = False,
        **kw,
    ):
        if self._tpl is None:
            raise ValueError("No chat_template found in checkpoint directory")
        if continue_final_message and add_generation_prompt:
            raise ValueError(
                "continue_final_message and add_generation_prompt are not compatible."
            )
        render_msgs = messages
        cont_tag = "CONTINUE_FINAL_MESSAGE_TAG "
        final_text = ""
        if continue_final_message:
            import copy

            field = continue_final_message if isinstance(continue_final_message, str) else "content"
            if not render_msgs:
                raise ValueError("continue_final_message requires at least one message")
            render_msgs = copy.deepcopy(list(render_msgs))
            last = render_msgs[-1]
            if not isinstance(last, dict) or last.get(field) is None:
                raise ValueError(
                    f'continue_final_message is set but the final message has no "{field}" to continue!'
                )
            val = last[field]
            if isinstance(val, (list, tuple)):
                found = False
                for blk in reversed(val):
                    if isinstance(blk, dict) and "text" in blk:
                        final_text = str(blk["text"])
                        blk["text"] = final_text + cont_tag
                        found = True
                        break
                if not found:
                    raise ValueError(
                        "continue_final_message is set but no text block was found in the final message!"
                    )
            else:
                final_text = str(val)
                last[field] = final_text + cont_tag

        rendered = self._tpl.render(
            messages=render_msgs,
            bos_token=self.bos_token,
            eos_token=self.eos_token,
            add_generation_prompt=add_generation_prompt,
            **kw,
        )
        if continue_final_message:
            tag_stripped = cont_tag.strip()
            if (final_text.strip() not in rendered) or (tag_stripped not in rendered):
                raise ValueError(
                    "continue_final_message is set but the final message does not appear in the rendered chat!"
                )
            tag_loc = rendered.rindex(tag_stripped)
            if rendered[tag_loc : tag_loc + len(cont_tag)] == cont_tag:
                rendered = rendered[:tag_loc]
            else:
                rendered = rendered[:tag_loc].rstrip()
        if not tokenize and not return_tensors and not return_dict:
            return rendered
        ids = self.encode(rendered, add_special_tokens=False)
        if return_tensors == "pt":
            import torch

            t = torch.tensor([ids], dtype=torch.long)
            return {"input_ids": t} if return_dict else t
        return {"input_ids": ids} if return_dict else ids


class Cascade3Tokenizer:
    """HF-compatible Cascade-3 tokenizer wrapper respecting `chat_template.jinja` and stop IDs `[11, 2]`."""

    def __init__(self, tok, *, backend_name: str | None = None):
        self._tok = tok
        self.backend_name: str = backend_name or (
            "lite" if isinstance(tok, _LiteTokenizerBackend) else type(tok).__module__.split(".")[0]
        )
        self._im_start_id = self._resolve_id(tok, DEFAULT_IM_START_TAG)
        im_end = self._resolve_id(tok, DEFAULT_IM_END_TAG)
        self._im_end_id = DEFAULT_IM_END_ID if im_end is None else int(im_end)
        eos = self._resolve_id(tok, DEFAULT_EOS_TAG)
        if eos is None:
            raw_eos = getattr(tok, "eos_token_id", None)
            eos = int(raw_eos) if isinstance(raw_eos, int) and raw_eos >= 0 else DEFAULT_EOS_ID
        self._eos_id = int(eos)
        ids = [self._im_end_id]
        if self._eos_id not in ids:
            ids.append(self._eos_id)
        if DEFAULT_EOS_ID not in ids and self._im_end_id == DEFAULT_IM_END_ID:
            ids.append(DEFAULT_EOS_ID)
        self.eos_token_ids: list[int] = ids

    @staticmethod
    def _resolve_id(tok, tag: str) -> int | None:
        fn = getattr(tok, "convert_tokens_to_ids", None)
        if not callable(fn):
            return None
        unk = getattr(tok, "unk_token_id", None)
        try:
            tid = fn(tag)
        except Exception:  # noqa: BLE001
            return None
        if not isinstance(tid, int) or tid < 0 or (unk is not None and tid == unk):
            return None
        return int(tid)

    def __getattr__(self, name: str):
        return getattr(self._tok, name)

    def __len__(self) -> int:
        return len(self._tok)

    def template_marks(self) -> tuple[int, list[int], int] | None:
        """User-turn marks `(<|im_start|>, user_role_ids, <|im_end|>)` for server `_marks_of`."""
        if self._im_start_id is None or self._im_end_id is None:
            return None
        role_ids = list(self._tok.encode("user", add_special_tokens=False))
        if not role_ids:
            return None
        return (int(self._im_start_id), [int(t) for t in role_ids], int(self._im_end_id))

    def assistant_end_id(self) -> int:
        """Assistant turn terminator token id (`<|im_end|>` = 11)."""
        return int(self._im_end_id)

    @staticmethod
    def _normalize_messages(messages):
        """Ensure assistant `tool_calls[*].function.arguments` is a `dict` for `chat_template.jinja`'s `|items`."""
        if not isinstance(messages, (list, tuple)):
            return messages
        out = []
        for msg in messages:
            if not isinstance(msg, dict):
                out.append(msg)
                continue
            if msg.get("role") == "assistant" and isinstance(msg.get("tool_calls"), list):
                new_tcs = []
                for tc in msg["tool_calls"]:
                    if not isinstance(tc, dict):
                        new_tcs.append(tc)
                        continue
                    fn = tc.get("function")
                    if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                        raw = fn["arguments"].strip()
                        try:
                            parsed = json.loads(raw) if raw else {}
                        except ValueError:
                            parsed = {"_raw": fn["arguments"]}
                        if not isinstance(parsed, dict):
                            parsed = {"value": parsed}
                        new_tcs.append({**tc, "function": {**fn, "arguments": parsed}})
                    elif isinstance(tc.get("arguments"), str):
                        raw = tc["arguments"].strip()
                        try:
                            parsed = json.loads(raw) if raw else {}
                        except ValueError:
                            parsed = {"_raw": tc["arguments"]}
                        if not isinstance(parsed, dict):
                            parsed = {"value": parsed}
                        new_tcs.append({**tc, "arguments": parsed})
                    else:
                        new_tcs.append(tc)
                out.append({**msg, "tool_calls": new_tcs})
            else:
                out.append(msg)
        return out

    def __call__(self, *args, **kwargs):
        return self._tok(*args, **kwargs)

    def encode(self, *args, **kwargs):
        return self._tok.encode(*args, **kwargs)

    def decode(self, *args, **kwargs):
        return self._tok.decode(*args, **kwargs)

    def batch_decode(self, sequences, *args, **kwargs) -> list[str]:
        return [self.decode(seq, *args, **kwargs) for seq in sequences]

    def apply_chat_template(self, messages, *args, **kwargs):
        kw = dict(kwargs)
        kw.setdefault("enable_thinking", True)
        kw.setdefault("truncate_history_thinking", False)
        return self._tok.apply_chat_template(self._normalize_messages(messages), *args, **kw)


def load_tokenizer(path: str) -> Cascade3Tokenizer:
    try:
        from transformers import AutoTokenizer

        tok = Cascade3Tokenizer(AutoTokenizer.from_pretrained(path), backend_name="transformers")
    except ModuleNotFoundError:
        tok = Cascade3Tokenizer(_LiteTokenizerBackend(path), backend_name="lite")
    print(f"[cascade3] tokenizer backend: {tok.backend_name}", flush=True)
    return tok
